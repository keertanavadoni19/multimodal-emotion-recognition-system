"""
routes/text_routes.py
=======================
Text Sentiment Analysis blueprint.

Accepts raw text input (typed by the user, or the transcription output
from the Speech-to-Text module) and runs a pretrained DistilBERT SST-2
sentiment classifier on it. Also exposes a convenience endpoint that
pulls the latest transcription from the shared SessionStore, so the
frontend can offer a "Use transcribed text" button.
"""

import logging

from flask import Blueprint, render_template, request, jsonify

from utils.text_sentiment import TextSentimentAnalyzer
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

text_bp = Blueprint("text", __name__)

store = SessionStore()

_text_model = None


def get_text_model():
    global _text_model
    if _text_model is None:
        logger.info("Loading Text Sentiment model (DistilBERT SST-2)...")
        _text_model = TextSentimentAnalyzer()
        logger.info("Text Sentiment model loaded.")
    return _text_model


@text_bp.route("/")
def text_page():
    """Render the Text Sentiment Analysis page."""
    return render_template("text_sentiment.html", active_page="text")


@text_bp.route("/analyze", methods=["POST"])
def analyze_text():
    """
    Accept JSON: { "text": "..." }
    Returns sentiment label, confidence, and full probability distribution.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    if len(text) > 2000:
        return jsonify({"error": "Text too long (max 2000 characters)"}), 400

    try:
        model = get_text_model()
        result = model.predict(text)
    except Exception as e:
        logger.exception("Text sentiment analysis failed")
        return jsonify({"error": f"Analysis failed: {e}"}), 500

    response = {
        "text": text,
        "sentiment": result["sentiment"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "unified_emotion": result["unified_emotion"],   # <-- added
    }
    # Persist into shared session store for fusion + explainability
    store.set_modality_result("text", {
        "text": text,
        "sentiment": result["sentiment"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "unified_emotion": result["unified_emotion"],   # <-- added
    })

    return jsonify(response)


@text_bp.route("/latest-transcription")
def latest_transcription():
    """
    Convenience endpoint: returns the most recent Speech-to-Text
    transcription (if any) from the shared session store, so the
    frontend can pre-fill the text box with a "Use transcribed text"
    button instead of forcing the user to retype it.
    """
    transcription = store.get_modality_result("transcription")
    return jsonify({"text": transcription or ""})