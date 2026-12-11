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

from utils.fusion_engine import FusionEngine, collect_session_modalities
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
    results, timestamps = collect_session_modalities(store)
    modalities = {m: results[m] is not None for m in results}
    modalities["details"] = {
        m: {"available": results[m] is not None, "timestamp": timestamps[m],
            "source": (results[m] or {}).get("source") if isinstance(results[m], dict) else None}
        for m in results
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
    results, timestamps = collect_session_modalities(store)

    if not any(results.values()):
        return jsonify({
            "error": "No modality data available yet. Please run at least "
                     "one of: Webcam, Upload Video, Speech, or Text analysis first."
        }), 400

    try:
        fusion_result = engine.fuse(
            face_result=results["face"],
            voice_result=results["voice"],
            text_result=results["text"],
            behavior_result=results["behavior"],
            timestamps=timestamps,
        )
    except ValueError as e:
        # Data exists but none of it is usable (e.g. failed analyses)
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Fusion failed")
        return jsonify({"error": f"Fusion failed: {e}"}), 500

    face = results["face"]
    fusion_result["face_source"] = face.get("source") if face else None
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