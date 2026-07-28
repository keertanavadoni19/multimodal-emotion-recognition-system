"""
routes/fusion_routes.py
=========================
Feature Fusion blueprint.

Reads whatever modality results are currently available in the shared
SessionStore (face/video emotion, voice emotion, text sentiment,
behavioral snapshot), combines them using a weighted fusion strategy
(utils/fusion_engine.py), and produces one final unified prediction:

    { final_emotion, final_sentiment, confidence, per_modality_breakdown }

This result is also persisted back into SessionStore under "fusion" so
the Results page and Explainability module can reuse it without
recomputing.
"""

import logging

from flask import Blueprint, render_template, jsonify

from utils.fusion_engine import FusionEngine
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

fusion_bp = Blueprint("fusion", __name__)

store = SessionStore()
engine = FusionEngine()


@fusion_bp.route("/")
def fusion_page():
    """Render the Feature Fusion page."""
    return render_template("fusion.html", active_page="fusion")


@fusion_bp.route("/available-modalities")
def available_modalities():
    """
    Tells the frontend which modalities currently have data available
    in the session store, so the UI can show checkmarks/greyed-out
    cards for face/voice/text/behavior before the user clicks "Fuse".
    """
    modalities = {
        "face": store.get_modality_result("face_video") is not None,
        "voice": store.get_modality_result("voice") is not None,
        "text": store.get_modality_result("text") is not None,
        "behavior": store.get_modality_result("behavior") is not None,
    }
    return jsonify(modalities)


@fusion_bp.route("/run", methods=["POST"])
def run_fusion():
    """
    Execute the weighted fusion across all available modalities and
    return the final unified prediction. Modalities with no data are
    automatically excluded and remaining weights are re-normalized
    (handled inside FusionEngine).
    """
    face_result = store.get_modality_result("face_video")
    voice_result = store.get_modality_result("voice")
    text_result = store.get_modality_result("text")
    behavior_result = store.get_modality_result("behavior")

    if not any([face_result, voice_result, text_result, behavior_result]):
        return jsonify({
            "error": "No modality data available yet. Please run at least "
                     "one of: Webcam, Upload Video, Speech, or Text analysis first."
        }), 400

    try:
        fusion_result = engine.fuse(
            face_result=face_result,
            voice_result=voice_result,
            text_result=text_result,
            behavior_result=behavior_result,
        )
    except Exception as e:
        logger.exception("Fusion failed")
        return jsonify({"error": f"Fusion failed: {e}"}), 500

    # Persist final fused result for Results + Explainability pages
    store.set_modality_result("fusion", fusion_result)

    return jsonify(fusion_result)


@fusion_bp.route("/latest")
def latest_fusion():
    """Return the most recently computed fusion result, if any."""
    fusion_result = store.get_modality_result("fusion")
    if fusion_result is None:
        return jsonify({"error": "No fusion result computed yet"}), 404
    return jsonify(fusion_result)