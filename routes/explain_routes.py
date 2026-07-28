"""
routes/explain_routes.py
==========================
Explainable AI blueprint (SHAP + LIME).

Real-time, per-frame SHAP/LIME on deep CNNs or transformers is too slow
for a live dashboard, so — as is standard practice in production XAI
tooling — explanations are generated ON DEMAND for a captured sample:

  - Text Sentiment: SHAP + LIME explain which WORDS drove the
    DistilBERT prediction.
  - Facial Emotion: SHAP + LIME explain which IMAGE REGIONS drove the
    FER prediction, using the last captured webcam frame.

Both explain_text_sentiment_shap() and explain_face_emotion_shap() in
utils/explainability.py NEVER raise — they always return a structured
dict with a "success" flag, so these routes always respond HTTP 200
for a *computed* result (whether SHAP succeeded or gracefully failed).
The only 400 responses here are genuine precondition errors (no prior
analysis / capture available yet).

Each computed explanation is persisted into the shared SessionStore
(under "shap_text", "lime_text", "shap_face", "lime_face") so the AI
Emotion Analysis Report Generator can include real summaries.
"""

import logging

from flask import Blueprint, render_template, jsonify

from utils.explainability import (
    explain_text_sentiment_shap,
    explain_text_sentiment_lime,
    explain_face_emotion_shap,
    explain_face_emotion_lime,
)
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

explain_bp = Blueprint("explain", __name__)

store = SessionStore()


@explain_bp.route("/")
def explain_page():
    """Render the Explainable AI page."""
    return render_template("explain.html", active_page="explain")


@explain_bp.route("/text/shap", methods=["POST"])
def explain_text_shap():
    """
    Run SHAP on the most recent text sentiment result.

    explain_text_sentiment_shap() never raises — it internally catches
    all exceptions and returns {"success": False, "message": "SHAP
    explanation is currently unavailable."} instead, so this route
    always returns HTTP 200 with a computed result. The only 400 here
    is the precondition check below.
    """
    text_result = store.get_modality_result("text")
    if not text_result or not text_result.get("text"):
        return jsonify({
            "error": "No text analysis available yet. Run Text Sentiment Analysis first."
        }), 400

    result = explain_text_sentiment_shap(text_result["text"])

    if result.get("success"):
        store.set_modality_result("shap_text", result)
    else:
        logger.warning("SHAP text explanation unavailable: %s", result.get("message"))

    return jsonify(result)


@explain_bp.route("/face/shap", methods=["POST"])
def explain_face_shap():
    """
    Run SHAP on the last captured webcam face crop, using a
    model-agnostic Image-masker explainer (see
    utils.explainability.explain_face_emotion_shap for why this avoids
    GradientExplainer/DeepExplainer's Keras 3.x incompatibility).

    Like the text SHAP route, this never returns a 500 for an internal
    SHAP failure — only the precondition check below is a genuine 400.
    """
    from routes.webcam_routes import get_detector

    detector = get_detector()
    if detector.last_face_crop is None:
        return jsonify({
            "error": "No face capture available yet. Run Live Webcam Analysis first "
                     "so a face frame can be captured for explanation."
        }), 400

    result = explain_face_emotion_shap(detector.last_face_crop, detector)

    if result.get("success"):
        store.set_modality_result("shap_face", result)
    else:
        logger.warning("SHAP face explanation unavailable: %s", result.get("message"))

    return jsonify(result)


@explain_bp.route("/text/lime", methods=["POST"])
def explain_text_lime():
    """
    Run LIME on the most recent text sentiment result.
    Returns per-word local explanation + a rendered plot. UNCHANGED.
    """
    text_result = store.get_modality_result("text")
    if not text_result or not text_result.get("text"):
        return jsonify({
            "error": "No text analysis available yet. Run Text Sentiment Analysis first."
        }), 400

    try:
        result = explain_text_sentiment_lime(text_result["text"])
    except Exception as e:
        logger.exception("LIME text explanation failed")
        return jsonify({"error": f"LIME explanation failed: {e}"}), 500

    store.set_modality_result("lime_text", result)

    return jsonify(result)


@explain_bp.route("/face/lime", methods=["POST"])
def explain_face_lime():
    """
    Run LIME on the most recently captured webcam frame to show which
    image regions (superpixels) most influenced the predicted emotion.
    UNCHANGED.
    """
    from routes.webcam_routes import get_detector

    detector = get_detector()
    if detector.last_face_crop is None:
        return jsonify({
            "error": "No face capture available yet. Run Live Webcam Analysis first "
                     "so a face frame can be captured for explanation."
        }), 400

    try:
        result = explain_face_emotion_lime(detector.last_face_crop, detector)
    except Exception as e:
        logger.exception("LIME face explanation failed")
        return jsonify({"error": f"LIME face explanation failed: {e}"}), 500

    store.set_modality_result("lime_face", result)

    return jsonify(result)


@explain_bp.route("/available")
def available_explanations():
    """
    Tells the frontend which explanation types can currently be run,
    based on what data/captures are available in the session.

    UPDATED: now also reports "face_shap" availability (same
    precondition as face_lime — a captured face crop must exist).
    """
    from routes.webcam_routes import get_detector

    text_available = store.get_modality_result("text") is not None
    try:
        detector = get_detector()
        face_available = detector.last_face_crop is not None
    except Exception:
        face_available = False

    return jsonify({
        "text_shap": text_available,
        "text_lime": text_available,
        "face_shap": face_available,
        "face_lime": face_available,
    })