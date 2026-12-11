"""
routes/explain_routes.py
==========================
Explainable AI blueprint (SHAP + LIME), computed ON DEMAND for the most
recent analysis of each modality:

  - Text   : which words drove the DistilBERT sentiment prediction
  - Face   : which regions of the last captured webcam face drove the FER
             prediction
  - Speech : which time segments of the last analysed audio clip drove the
             speech emotion prediction

All explainer functions in utils/explainability.py return a dict with a
"success" flag and never raise. Responses:
  - 200 {"success": true, ...}              explanation computed
  - 200 {"success": false, "message": ...}  explanation could not be computed
  - 400 {"error": ...}                      nothing analysed yet (precondition)
  - 503 {"error": ...}                      the underlying model is unavailable

Successful explanations are stored in the SessionStore ("shap_text",
"lime_text", "shap_face", "lime_face", "shap_speech", "lime_speech") so the
PDF report can include them.
"""

import logging
import os

from flask import Blueprint, render_template, jsonify

from utils import model_registry
from utils.explainability import (
    explain_text_sentiment_shap,
    explain_text_sentiment_lime,
    explain_face_emotion_shap,
    explain_face_emotion_lime,
    explain_speech_emotion_shap,
    explain_speech_emotion_lime,
)
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

explain_bp = Blueprint("explain", __name__)

store = SessionStore()

NO_TEXT = "No text analysis available yet. Run Text Sentiment Analysis first."
NO_FACE = ("No face capture available yet. Run Live Webcam Analysis first "
           "so a face frame can be captured for explanation.")
NO_AUDIO = "No analysed audio available yet. Run Speech analysis (or upload a video with speech) first."


def _respond(result, store_key):
    if result.get("success"):
        store.set_modality_result(store_key, result)
    else:
        logger.warning("%s unavailable: %s", store_key, result.get("message"))
    return jsonify(result)


def _text_or_none():
    text_result = store.get_modality_result("text")
    return text_result.get("text") if text_result else None


def _face_detector_with_capture():
    """Return the FER detector if a webcam face was captured, else None.
    Never loads the model just to answer that nothing was captured."""
    if not model_registry.is_loaded("face"):
        return None
    detector = model_registry.get_face_detector()
    return detector if detector.last_face_crop is not None else None


def _audio_path_or_none():
    path = store.get_modality_result("voice_audio")
    return path if path and os.path.exists(path) else None


def _with_voice_context(result):
    """Attach which stored recording is being explained, and check that the
    explained emotion is the one shown on the Speech page."""
    voice = store.get_modality_result("voice") or {}
    if result.get("success"):
        result["recording_id"] = voice.get("recording_id")
        result["audio_source"] = voice.get("source")
        result["analysis_emotion"] = voice.get("emotion")
        result["matches_analysis"] = voice.get("emotion") == result.get("predicted_emotion")
    return result


def _model_or_error(getter, name):
    try:
        return getter(), None
    except Exception as e:
        logger.exception("%s model unavailable", name)
        return None, (jsonify({"error": f"The {name} model is unavailable: {e}"}), 503)


@explain_bp.route("/")
def explain_page():
    """Render the Explainable AI page."""
    return render_template("explain.html", active_page="explain")


# ---------------------------------------------------------------- text
@explain_bp.route("/text/shap", methods=["POST"])
def explain_text_shap():
    text = _text_or_none()
    if not text:
        return jsonify({"error": NO_TEXT}), 400
    _, err = _model_or_error(model_registry.get_text_model, "text sentiment")
    if err:
        return err
    return _respond(explain_text_sentiment_shap(text), "shap_text")


@explain_bp.route("/text/lime", methods=["POST"])
def explain_text_lime():
    text = _text_or_none()
    if not text:
        return jsonify({"error": NO_TEXT}), 400
    _, err = _model_or_error(model_registry.get_text_model, "text sentiment")
    if err:
        return err
    return _respond(explain_text_sentiment_lime(text), "lime_text")


# ---------------------------------------------------------------- face
@explain_bp.route("/face/shap", methods=["POST"])
def explain_face_shap():
    detector = _face_detector_with_capture()
    if detector is None:
        return jsonify({"error": NO_FACE}), 400
    return _respond(explain_face_emotion_shap(detector.last_face_crop, detector), "shap_face")


@explain_bp.route("/face/lime", methods=["POST"])
def explain_face_lime():
    detector = _face_detector_with_capture()
    if detector is None:
        return jsonify({"error": NO_FACE}), 400
    return _respond(explain_face_emotion_lime(detector.last_face_crop, detector), "lime_face")


# ---------------------------------------------------------------- speech
@explain_bp.route("/speech/shap", methods=["POST"])
def explain_speech_shap():
    path = _audio_path_or_none()
    if not path:
        return jsonify({"error": NO_AUDIO}), 400
    ser, err = _model_or_error(model_registry.get_ser_model, "speech emotion")
    if err:
        return err
    return _respond(_with_voice_context(explain_speech_emotion_shap(path, ser)), "shap_speech")


@explain_bp.route("/speech/lime", methods=["POST"])
def explain_speech_lime():
    path = _audio_path_or_none()
    if not path:
        return jsonify({"error": NO_AUDIO}), 400
    ser, err = _model_or_error(model_registry.get_ser_model, "speech emotion")
    if err:
        return err
    return _respond(_with_voice_context(explain_speech_emotion_lime(path, ser)), "lime_speech")


@explain_bp.route("/available")
def available_explanations():
    """Which explanations can run, based on what has been analysed so far."""
    text_available = bool(_text_or_none())
    face_available = _face_detector_with_capture() is not None
    speech_available = _audio_path_or_none() is not None
    return jsonify({
        "text_shap": text_available,
        "text_lime": text_available,
        "face_shap": face_available,
        "face_lime": face_available,
        "speech_shap": speech_available,
        "speech_lime": speech_available,
    })
