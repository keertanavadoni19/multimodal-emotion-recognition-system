"""
routes/speech_routes.py
=========================
Speech Emotion Recognition (SER) + Speech-to-Text (STT) blueprint.

The two pipelines are now INDEPENDENT requests:

  POST /speech/analyze      audio upload -> Wav2Vec2 emotion result only
                            (returns as soon as the model has run)
  POST /speech/transcribe   {"recording_id"} -> Google Web Speech transcript
                            for that same recording
  GET  /speech/model-status whether the Wav2Vec2 model is loaded / loading
  POST /speech/warmup       start loading the model in the background

Why: previously one request ran SER and then STT. The emotion result could
not be shown until the (network-bound, previously timeout-less) transcription
finished, and the two results were stored separately, so after a failed run
the session could pair an OLD emotion with a NEW transcript (or vice versa).
That mismatch then appeared on the Results page, in the PDF report and in the
Text page's "Use Transcribed Text".

Now every analysed recording gets a recording_id. The stored "voice" result
carries that id, a new emotion result clears any older transcript, and a
transcript is stored only if it belongs to the recording whose emotion is
currently stored. Transcription results are never written into the emotion
result and can never hide or replace it.
"""

import collections
import logging
import os
import threading
import time
import uuid

from flask import Blueprint, render_template, request, jsonify
from werkzeug.utils import secure_filename

import config
from utils import model_registry
from utils.audio_utils import convert_to_wav as _ffmpeg_convert_to_wav
from utils.speech_to_text import transcribe_audio
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

speech_bp = Blueprint("speech", __name__)

store = SessionStore()

# recording_id -> {"wav_path", "created_at", "emotion_ok"} (most recent N only)
_recordings = collections.OrderedDict()
_recordings_lock = threading.Lock()
MAX_RECORDINGS = 50

_warmup = {"thread": None, "error": None, "started_at": None}
_warmup_lock = threading.Lock()


def get_ser_model():
    """Shared, lazily-loaded Speech Emotion Recognizer (Wav2Vec2)."""
    return model_registry.get_ser_model()


def allowed_audio_file(filename):
    """Check whether the uploaded filename has an allowed audio extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in config.Config.ALLOWED_AUDIO_EXTENSIONS


def convert_to_wav(input_path):
    """
    Convert any supported input audio (webm/ogg/mp3/m4a/wav) to a clean
    16 kHz mono WAV (ffmpeg from PATH or the binary bundled with
    imageio-ffmpeg, so it also works on Windows without installing ffmpeg).
    """
    return _ffmpeg_convert_to_wav(input_path)


# ---------------------------------------------------------------------------
# Session helpers (also used by the Upload Video pipeline)
# ---------------------------------------------------------------------------
def save_voice_result(emotion_result, wav_path, source, recording_id=None, transcript_text=None):
    """
    Store a SUCCESSFUL speech-emotion result for fusion / results / report /
    SHAP-LIME. Any transcript from an earlier recording is cleared, so the
    stored transcript always belongs to the stored emotion.
    """
    recording_id = recording_id or uuid.uuid4().hex
    store.set_modality_result("voice", {
        "emotion": emotion_result.get("emotion"),
        "confidence": emotion_result.get("confidence"),
        "probabilities": emotion_result.get("probabilities"),
        "probability_source": emotion_result.get("probability_source"),
        "raw_dimensions": emotion_result.get("raw_dimensions"),
        "duration_sec": emotion_result.get("duration_sec"),
        "source": source,
        "recording_id": recording_id,
        "updated_at": time.time(),
    })
    store.set_modality_result("voice_audio", wav_path)
    if transcript_text:
        store.set_modality_result("transcription", transcript_text)
    else:
        store.clear_key("transcription")
    return recording_id


def _current_voice_recording_id():
    voice = store.get_modality_result("voice") or {}
    return voice.get("recording_id")


def _remember_recording(recording_id, wav_path, emotion_ok):
    with _recordings_lock:
        _recordings[recording_id] = {"wav_path": wav_path, "created_at": time.time(),
                                     "emotion_ok": emotion_ok}
        while len(_recordings) > MAX_RECORDINGS:
            _recordings.popitem(last=False)


# ---------------------------------------------------------------------------
# Pages / model status
# ---------------------------------------------------------------------------
@speech_bp.route("/")
def speech_page():
    """Render the Speech Emotion Recognition + Speech-to-Text page."""
    return render_template("speech.html", active_page="speech")


def _model_status():
    loaded = model_registry.is_loaded("ser")
    with _warmup_lock:
        t = _warmup["thread"]
        loading = bool(t and t.is_alive()) and not loaded
        error = None if loaded else _warmup["error"]
    return {"loaded": loaded, "loading": loading, "error": error,
            "model": config.SER_MODEL_NAME}


@speech_bp.route("/model-status")
def model_status():
    return jsonify(_model_status())


@speech_bp.route("/warmup", methods=["POST"])
def warmup():
    """Load the Wav2Vec2 model in the background (first load can take ~1 min)."""
    if model_registry.is_loaded("ser"):
        return jsonify(_model_status())

    def _load():
        try:
            get_ser_model()
        except Exception as e:  # reported via /model-status
            logger.exception("Background Wav2Vec2 load failed")
            with _warmup_lock:
                _warmup["error"] = str(e)

    with _warmup_lock:
        t = _warmup["thread"]
        if not (t and t.is_alive()):
            _warmup["error"] = None
            _warmup["started_at"] = time.time()
            _warmup["thread"] = threading.Thread(target=_load, name="ser-warmup", daemon=True)
            _warmup["thread"].start()
    return jsonify(_model_status())


# ---------------------------------------------------------------------------
# 1. Speech emotion recognition
# ---------------------------------------------------------------------------
@speech_bp.route("/analyze", methods=["POST"])
def analyze_audio():
    """
    Accept an audio upload, run the Wav2Vec2 speech emotion model and return
    {"recording_id", "emotion": {...}}. Transcription is a separate request
    (POST /speech/transcribe) so it can never delay or replace this result.
    """
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Browser MediaRecorder sends e.g. "blob" or "recording.webm"
    raw_filename = secure_filename(file.filename) or "recording.webm"
    if "." not in raw_filename:
        raw_filename += ".webm"

    if not allowed_audio_file(raw_filename):
        return jsonify({
            "error": f"Unsupported audio format. Allowed: "
                     f"{', '.join(sorted(config.Config.ALLOWED_AUDIO_EXTENSIONS))}"
        }), 400

    recording_id = uuid.uuid4().hex
    raw_path = os.path.join(config.AUDIO_UPLOAD_DIR, f"{recording_id}_{raw_filename}")
    file.save(raw_path)

    try:
        wav_path = convert_to_wav(raw_path)
    except Exception as e:
        logger.exception("Audio conversion failed")
        return jsonify({"error": f"Could not decode the recording: {e}"}), 400

    started = time.perf_counter()
    try:
        emotion_result = get_ser_model().predict(wav_path)
        emotion_result["inference_ms"] = round((time.perf_counter() - started) * 1000, 1)
    except ValueError as e:  # too short / silent: a problem with the audio
        emotion_result = {"emotion": None, "confidence": 0.0, "probabilities": {},
                          "raw_dimensions": {}, "error": str(e)}
    except Exception as e:  # model could not be loaded / run
        logger.exception("Speech emotion recognition failed")
        emotion_result = {"emotion": None, "confidence": 0.0, "probabilities": {},
                          "raw_dimensions": {}, "error": f"Speech emotion model error: {e}"}

    ok = bool(emotion_result.get("emotion"))
    _remember_recording(recording_id, wav_path, ok)
    if ok:
        save_voice_result(emotion_result, wav_path, "microphone", recording_id=recording_id)

    return jsonify({
        "recording_id": recording_id,
        "emotion": emotion_result,
        "saved_for_fusion": ok,
    })


# ---------------------------------------------------------------------------
# 2. Speech-to-text (separate request, same recording)
# ---------------------------------------------------------------------------
@speech_bp.route("/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json(silent=True) or {}
    recording_id = str(data.get("recording_id") or "")
    with _recordings_lock:
        rec = _recordings.get(recording_id)
    if not rec or not os.path.exists(rec["wav_path"]):
        return jsonify({"error": "Unknown or expired recording_id. Analyze the recording first."}), 404

    try:
        result = transcribe_audio(rec["wav_path"])
    except Exception as e:
        logger.exception("Speech-to-text failed")
        result = {"text": "", "success": False, "error": str(e)}

    # Store only if this transcript belongs to the emotion currently stored.
    stored = False
    if result.get("success") and result.get("text") and _current_voice_recording_id() == recording_id:
        store.set_modality_result("transcription", result["text"])
        stored = True

    return jsonify({"recording_id": recording_id, "transcription": result,
                    "saved_with_emotion": stored})


@speech_bp.route("/latest-transcription")
def latest_transcription():
    """Most recent transcript (belongs to the stored speech-emotion result)."""
    transcription = store.get_modality_result("transcription")
    return jsonify({"text": transcription or ""})


@speech_bp.route("/latest-emotion")
def latest_emotion():
    """Most recent stored speech emotion result, without running a new analysis."""
    voice_result = store.get_modality_result("voice")
    if voice_result is None:
        return jsonify({"error": "No speech emotion analysis available yet"}), 404
    return jsonify(voice_result)
