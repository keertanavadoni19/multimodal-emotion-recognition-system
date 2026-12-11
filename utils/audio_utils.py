"""
utils/audio_utils.py
======================
Audio helpers shared by the Speech page, the Upload Video pipeline and the
Unity API.

ffmpeg is located in this order:
  1. an ``ffmpeg`` executable on PATH;
  2. the binary bundled with the ``imageio-ffmpeg`` package (already in
     requirements.txt) - so Windows users do NOT need to install ffmpeg
     separately.
"""

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)

TARGET_SR = 16000
_ffmpeg_path = None


class NoAudioStreamError(RuntimeError):
    """Raised when a media file has no audio track."""


def get_ffmpeg_exe():
    global _ffmpeg_path
    if _ffmpeg_path:
        return _ffmpeg_path
    path = shutil.which("ffmpeg")
    if not path:
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as e:  # pragma: no cover - depends on install
            raise RuntimeError(
                "ffmpeg not found. Install it or `pip install imageio-ffmpeg`."
            ) from e
    _ffmpeg_path = path
    _configure_pydub(path)
    return path


def _configure_pydub(path):
    try:
        from pydub import AudioSegment
        AudioSegment.converter = path
        AudioSegment.ffmpeg = path
    except Exception:  # pragma: no cover
        pass


def _run_ffmpeg(args, timeout=600):
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"] + args
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    return proc.returncode, proc.stderr.decode("utf-8", "replace")


def convert_to_wav(input_path, output_path=None):
    """
    Convert any audio/video file ffmpeg understands (webm, ogg, mp3, m4a,
    wav, mp4, ...) into a 16 kHz mono 16-bit PCM WAV. Returns the WAV path.
    Raises NoAudioStreamError if the input has no audio track.
    """
    if output_path is None:
        output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    code, err = _run_ffmpeg([
        "-i", input_path, "-vn", "-ac", "1", "-ar", str(TARGET_SR),
        "-acodec", "pcm_s16le", "-f", "wav", output_path,
    ])
    if code != 0:
        low = err.lower()
        if ("does not contain any stream" in low or "matches no streams" in low
                or "output file #0 does not contain" in low or "no audio" in low):
            raise NoAudioStreamError("The file has no audio track.")
        raise RuntimeError(f"ffmpeg conversion failed: {err.strip()[:500]}")
    if not os.path.exists(output_path) or os.path.getsize(output_path) <= 44:
        raise NoAudioStreamError("The file has no audio track (empty audio output).")
    return output_path


def has_audio_stream(path):
    """Best-effort check for an audio stream using ffmpeg's stream listing."""
    proc = subprocess.run([get_ffmpeg_exe(), "-hide_banner", "-i", path],
                          capture_output=True, timeout=60)
    return "Audio:" in proc.stderr.decode("utf-8", "replace")


def wav_duration_sec(wav_path):
    import soundfile as sf
    info = sf.info(wav_path)
    return info.frames / float(info.samplerate) if info.samplerate else 0.0
