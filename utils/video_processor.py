"""
utils/video_processor.py
==========================
Uploaded-video analysis pipeline (used by routes/video_routes.py).

1. Facial emotion: frames are sampled at config.VIDEO_TIMELINE_SAMPLE_RATE
   and run through the mini_XCEPTION FER model -> timestamped timeline.
2. Audio: the audio track is extracted with ffmpeg (16 kHz mono WAV) and
   passed through
     - the Wav2Vec2 speech emotion model, and
     - speech-to-text (utils/speech_to_text.py).
   Videos without an audio track are reported as such (not as an error).

Each stage reports its own status, so one failing stage (e.g. no internet
for transcription) never hides the results of the others.
"""

import logging
import os

import cv2

import config
from utils.audio_utils import convert_to_wav, NoAudioStreamError
from utils.face_emotion import summarize_face_timeline

logger = logging.getLogger(__name__)


def _short_error(e, limit=160):
    """Readable one-line error for the UI (full traceback goes to the log)."""
    text = str(e).splitlines()[0] if str(e) else type(e).__name__
    if "huggingface.co" in text or "MaxRetryError" in text or "ProxyError" in text:
        return ("Model could not be downloaded (no internet connection?). "
                "Run `python download_models.py` while online.")
    return text if len(text) <= limit else text[:limit] + "..."


def analyze_video_frames(video_path, detector, progress_cb=None):
    """Run FER on sampled frames. Returns (timeline, duration_sec)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {os.path.basename(video_path)}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps != fps:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_interval = max(1, int(round(fps / config.VIDEO_TIMELINE_SAMPLE_RATE)))

        timeline = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_interval == 0:
                result = detector.predict(frame, cache=False)
                timeline.append({
                    "timestamp": None,
                    "timestamp_sec": round(frame_idx / fps, 2),
                    "face_detected": result["face_detected"],
                    "emotion": result["emotion"] if result["face_detected"] else None,
                    "confidence": result["confidence"] if result["face_detected"] else 0.0,
                    "probabilities": result["probabilities"],
                })
                if progress_cb and total_frames > 0:
                    progress_cb(min(frame_idx / total_frames, 1.0))
            frame_idx += 1
        duration = frame_idx / fps if frame_idx else 0.0
        return timeline, round(duration, 2)
    finally:
        cap.release()


def analyze_video_audio(video_path, ser_getter=None, transcribe_fn=None, work_dir=None):
    """
    Extract the audio track and run SER + transcription.

    ser_getter: zero-arg callable returning a SpeechEmotionRecognizer
                (lazy, so the model only loads when audio exists).
    transcribe_fn: callable(wav_path) -> {"text", "success", "error"}
    Returns {"status": "ok"|"no_audio"|"error", "wav_path", "emotion",
             "transcription", "error"}.
    """
    work_dir = work_dir or os.path.dirname(video_path)
    base = os.path.splitext(os.path.basename(video_path))[0]
    wav_path = os.path.join(work_dir, base + "_audio.wav")
    out = {"status": "ok", "wav_path": None, "emotion": None, "transcription": None, "error": None}

    try:
        convert_to_wav(video_path, wav_path)
    except NoAudioStreamError:
        out.update(status="no_audio", error="The video has no audio track.")
        return out
    except Exception as e:
        logger.exception("Audio extraction failed")
        out.update(status="error", error=f"Audio extraction failed: {e}")
        return out
    out["wav_path"] = wav_path

    if ser_getter is not None:
        try:
            out["emotion"] = ser_getter().predict(wav_path)
        except Exception as e:
            logger.warning("Speech emotion on video audio failed: %s", e)
            out["emotion"] = {"emotion": None, "error": _short_error(e)}

    if transcribe_fn is not None:
        try:
            out["transcription"] = transcribe_fn(wav_path)
        except Exception as e:
            logger.warning("Transcription of video audio failed: %s", e)
            out["transcription"] = {"text": "", "success": False, "error": _short_error(e)}

    return out


def process_video(video_path, detector, ser_getter=None, transcribe_fn=None, progress_cb=None):
    """
    Full pipeline. Returns
        {"face": face_summary (schema of summarize_face_timeline),
         "audio": analyze_video_audio(...) result,
         "summary": {...}}  (summary is what the Upload page displays)
    """
    def face_progress(p):
        if progress_cb:
            progress_cb(p * 0.8)  # frames = first 80% of the progress bar

    timeline, duration = analyze_video_frames(video_path, detector, face_progress)
    face = summarize_face_timeline(timeline, source="video")
    if progress_cb:
        progress_cb(0.85)

    audio = analyze_video_audio(video_path, ser_getter=ser_getter, transcribe_fn=transcribe_fn)
    if progress_cb:
        progress_cb(1.0)

    voice = audio.get("emotion") or {}
    transcription = audio.get("transcription") or {}
    summary = {
        "duration_sec": duration,
        "total_sampled_frames": len(timeline),
        "face_frames": face["face_frames"],
        "dominant_emotion": face["dominant_emotion"],
        "emotion_distribution": face["emotion_distribution"],
        "mean_probabilities": face["mean_probabilities"],
        "audio_status": audio["status"],
        "audio_error": audio.get("error"),
        "voice_emotion": voice.get("emotion"),
        "voice_confidence": voice.get("confidence"),
        "voice_error": voice.get("error"),
        "voice_raw_dimensions": voice.get("raw_dimensions"),
        "transcription": transcription.get("text") or "",
        "transcription_error": transcription.get("error"),
    }
    return {"face": face, "audio": audio, "summary": summary, "timeline": timeline}
