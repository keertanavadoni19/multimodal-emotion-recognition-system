"""
routes/speech_routes.py
=========================
Speech Emotion Recognition + Speech-to-Text blueprint.

Accepts a recorded audio blob (from the browser's MediaRecorder API),
saves it to disk, converts it to a clean WAV, then runs two independent
pretrained pipelines on it:

  1. Speech Emotion Recognition (Wav2Vec2, dimensional arousal/valence/
     dominance -> mapped to discrete emotion) via utils/speech_emotion.py
  2. Speech-to-Text (Google Web Speech API via SpeechRecognition) via
     utils/speech_to_text.py

Both results are returned together and also pushed into the shared
SessionStore for later fusion + explainability.

FIX APPLIED: allowed_audio_file() is now actually invoked in
analyze_audio() — previously defined but never called, meaning
extension validation was dead code.
"""

import os
import time
import uuid
import logging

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

def get_ser_model():
    """Shared, lazily-loaded Speech Emotion Recognizer (Wav2Vec2)."""
    return model_registry.get_ser_model()


def allowed_audio_file(filename):
    """Check whether the uploaded filename has an allowed audio extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in config.Config.ALLOWED_AUDIO_EXTENSIONS


def convert_to_wav(input_path):
    """
    Convert any supported input audio (webm/ogg/mp3/m4a) to a clean
    16kHz mono WAV file, which both librosa and SpeechRecognition expect.
    (Previously pydub, which needed ffmpeg on PATH.)
    """
    # Uses ffmpeg from PATH or the binary bundled with imageio-ffmpeg, so it
    # also works on Windows machines without a separate ffmpeg install.
    return _ffmpeg_convert_to_wav(input_path)


@speech_bp.route("/")
def speech_page():
    """Render the Speech Emotion Recognition + Speech-to-Text page."""
    return render_template("speech.html", active_page="speech")


@speech_bp.route("/analyze", methods=["POST"])
def analyze_audio():
    """
    Accept an audio file upload (recorded via browser mic), run SER +
    Speech-to-Text, and return combined JSON results.
    """
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Browser MediaRecorder typically sends .webm — always accept it even
    # if the "filename" the browser gives is generic (e.g. "blob")
    raw_filename = secure_filename(file.filename) or "recording.webm"
    if "." not in raw_filename:
        raw_filename += ".webm"

    # ---- FIX: actually enforce the extension whitelist ----
    if not allowed_audio_file(raw_filename):
        return jsonify({
            "error": f"Unsupported audio format. Allowed: "
                     f"{', '.join(config.Config.ALLOWED_AUDIO_EXTENSIONS)}"
        }), 400

    unique_name = f"{uuid.uuid4().hex}_{raw_filename}"
    raw_path = os.path.join(config.AUDIO_UPLOAD_DIR, unique_name)
    file.save(raw_path)

    try:
        wav_path = convert_to_wav(raw_path)
    except Exception as e:
        logger.exception("Audio conversion failed")
        return jsonify({"error": f"Audio conversion failed: {e}"}), 500

    # ---- 1. Speech Emotion Recognition ----
    try:
        ser_model = get_ser_model()
        emotion_result = ser_model.predict(wav_path)
    except Exception as e:
        logger.exception("Speech emotion recognition failed")
        emotion_result = {
            "emotion": None,
            "confidence": 0.0,
            "probabilities": {},
            "raw_dimensions": {},
            "error": str(e),
        }

    # ---- 2. Speech-to-Text ----
    try:
        transcription_result = transcribe_audio(wav_path)
    except Exception as e:
        logger.exception("Speech-to-text failed")
        transcription_result = {"text": "", "success": False, "error": str(e)}

    response = {
        "emotion": emotion_result,
        "transcription": transcription_result,
    }

    # Persist into the shared session store for fusion + explainability -
    # ONLY successful results, so a failed run never replaces good data or
    # shows up in fusion as an "available" but empty modality.
    if emotion_result.get("emotion"):
        store.set_modality_result("voice", {
            "emotion": emotion_result.get("emotion"),
            "confidence": emotion_result.get("confidence"),
            "probabilities": emotion_result.get("probabilities"),
            "probability_source": emotion_result.get("probability_source"),
            "raw_dimensions": emotion_result.get("raw_dimensions"),
            "duration_sec": emotion_result.get("duration_sec"),
            "source": "microphone",
            "updated_at": time.time(),
        })
        # Keep the analysed WAV so SHAP/LIME can explain this exact clip
        store.set_modality_result("voice_audio", wav_path)
    if transcription_result.get("success") and transcription_result.get("text"):
        store.set_modality_result("transcription", transcription_result["text"])

    return jsonify(response)


@speech_bp.route("/latest-transcription")
def latest_transcription():
    """
    Convenience endpoint: returns the most recent Speech-to-Text
    transcription (if any) currently stored in the shared session store.
    """
    transcription = store.get_modality_result("transcription")
    return jsonify({"text": transcription or ""})


@speech_bp.route("/latest-emotion")
def latest_emotion():
    """
    Convenience endpoint: returns the most recent Speech Emotion
    Recognition result (if any) currently stored in the shared session
    store, without triggering a new analysis.
    """
    voice_result = store.get_modality_result("voice")
    if voice_result is None:
        return jsonify({"error": "No speech emotion analysis available yet"}), 404
    return jsonify(voice_result)