"""
routes/results_routes.py
==========================
Final Results Page blueprint.

Aggregates everything computed so far across the session:
  - Face/video emotion (from Live Webcam or Upload Video)
  - Voice emotion (from Speech Emotion Recognition)
  - Text sentiment
  - Behavioral snapshot
  - Fused final prediction (from Feature Fusion)

Renders a single comprehensive results page with charts, timeline, and
placeholders for SHAP/LIME explanation images (fetched client-side from
the /explain endpoints so this page loads fast even if explanations
haven't been generated yet).

Also exposes a JSON endpoint (/results/full) that returns the entire
aggregated session state — useful for debugging and for the frontend's
chart rendering (Chart.js needs raw JSON, not just server-rendered HTML).
"""

import logging

from flask import Blueprint, render_template, jsonify

from utils.fusion_engine import select_face_result
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

results_bp = Blueprint("results", __name__)

store = SessionStore()


def build_full_results():
    """Gather every modality result currently in the session store."""
    # "face_video" keeps its historical name for the frontend/report; it now
    # holds the most recent facial result from EITHER the live webcam or an
    # uploaded video (see "source").
    face_video, _ = select_face_result(store)
    voice = store.get_modality_result("voice")
    transcription = store.get_modality_result("transcription")
    text = store.get_modality_result("text")
    behavior = store.get_modality_result("behavior")
    fusion = store.get_modality_result("fusion")

    has_any_data = any([face_video, voice, text, behavior, fusion])

    return {
        "has_any_data": has_any_data,
        "face_video": face_video,
        "voice": voice,
        "transcription": transcription,
        "text": text,
        "behavior": behavior,
        "fusion": fusion,
        "timestamps": {k: store.get_timestamp(k) for k in
                       ("face_webcam", "face_video", "voice", "transcription", "text", "behavior", "fusion")},
    }


@results_bp.route("/")
def results_page():
    """Render the Final Results Page."""
    data = build_full_results()
    return render_template(
        "results.html",
        active_page="results",
        has_any_data=data["has_any_data"],
    )


@results_bp.route("/full")
def full_results_json():
    """
    Return the complete aggregated session state as JSON.
    The results.html template's JS calls this on page load to populate
    all charts, cards, and the emotion timeline.
    """
    return jsonify(build_full_results())


@results_bp.route("/reset", methods=["POST"])
def reset_session():
    """
    Clear all stored modality results, effectively starting a fresh
    analysis session. Useful between demo runs / different subjects.
    """
    store.clear_all()
    return jsonify({"status": "session reset"})