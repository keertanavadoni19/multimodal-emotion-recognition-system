"""
routes/report_routes.py
=========================
AI Emotion Analysis Report Generator blueprint.

Exposes a single endpoint that gathers everything currently in the
shared SessionStore (face/video, voice, text, behavior, fusion, and any
cached SHAP/LIME explanation results), generates a professional PDF
report via utils/report_generator.py, and streams it back to the
browser as a file download.
"""

import time
import logging

from flask import Blueprint, jsonify, send_file

from utils.fusion_engine import select_face_result
from utils.session_store import SessionStore
from utils.report_generator import generate_report

logger = logging.getLogger(__name__)

report_bp = Blueprint("report", __name__)

store = SessionStore()


@report_bp.route("/download")
def download_report():
    """
    Generate and download the AI Emotion Analysis Report as a PDF.

    Gathers all available modality results from SessionStore. If NO
    modality has been analyzed yet, returns a 400 JSON error instead of
    generating an empty/meaningless report. Individual missing
    modalities within an otherwise-populated session are handled
    gracefully inside report_generator.py ("Not Available" labels).
    """
    start_time = time.time()

    session_data = {
        "face_video": select_face_result(store)[0],  # newest of webcam / uploaded video
        "voice": store.get_modality_result("voice"),
        "transcription": store.get_modality_result("transcription"),
        "text": store.get_modality_result("text"),
        "behavior": store.get_modality_result("behavior"),
        "fusion": store.get_modality_result("fusion"),
        "shap_text": store.get_modality_result("shap_text"),
        "lime_text": store.get_modality_result("lime_text"),
        "lime_face": store.get_modality_result("lime_face"),
    }

    has_any_data = any([
        session_data["face_video"], session_data["voice"], session_data["text"],
        session_data["behavior"], session_data["fusion"],
    ])

    if not has_any_data:
        return jsonify({
            "error": "No analysis data available yet. Run at least one module "
                     "(Webcam, Speech, Text, or Behavior) before generating a report."
        }), 400

    # Attempt to grab the last captured webcam face crop for the report
    # screenshot. This is optional — if the Webcam module was never used,
    # or the detector isn't initialized yet, we gracefully fall back to
    # "Image Not Available" inside the PDF instead of failing.
    face_crop = None
    try:
        from utils import model_registry
        # Only use the crop if the FER model is already loaded (i.e. the
        # webcam was used) - never load a model just to make a report.
        if model_registry.is_loaded("face"):
            face_crop = model_registry.get_face_detector().last_face_crop
    except Exception as e:
        logger.warning("Could not retrieve last face crop for report screenshot: %s", e)
        face_crop = None

    try:
        pdf_path, filename = generate_report(session_data, face_crop_array=face_crop)
    except Exception as e:
        logger.exception("Report generation failed")
        return jsonify({"error": f"Report generation failed: {e}"}), 500

    elapsed = round(time.time() - start_time, 2)
    logger.info("Report generated in %.2fs: %s", elapsed, pdf_path)

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )