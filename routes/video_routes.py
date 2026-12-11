"""
routes/video_routes.py
========================
Upload Video blueprint.

Lets the user upload a video, then processes it in a background thread
(utils/video_processor.py):
  * facial emotion on frames sampled at config.VIDEO_TIMELINE_SAMPLE_RATE
    -> emotion timeline (Chart.js) + summary, saved as "face_video";
  * the AUDIO TRACK is extracted and passed through speech emotion
    recognition ("voice") and speech-to-text ("transcription").
Only successful results are saved for fusion; failures are reported per
stage. The frontend polls /video/status/<job_id>, then /video/timeline/<job_id>.
"""

import os
import time
import uuid
import logging
import threading

from flask import Blueprint, render_template, request, jsonify
from werkzeug.utils import secure_filename

import config
from utils import model_registry
from utils.session_store import SessionStore
from utils.speech_to_text import transcribe_audio
from routes.speech_routes import save_voice_result
from utils.video_processor import process_video

logger = logging.getLogger(__name__)

video_bp = Blueprint("video", __name__)

_jobs_lock = threading.Lock()
_jobs = {}

store = SessionStore()


def get_detector():
    return model_registry.get_face_detector()


def allowed_video_file(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in config.Config.ALLOWED_VIDEO_EXTENSIONS


def _set_progress(job_id, fraction):
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id]["progress"] = round(fraction * 100, 1)


def process_video_job(job_id, video_path):
    """Background worker: full video pipeline + persisting results."""
    try:
        detector = get_detector()
        result = process_video(
            video_path,
            detector,
            ser_getter=model_registry.get_ser_model,
            transcribe_fn=transcribe_audio,
            progress_cb=lambda f: _set_progress(job_id, f),
        )
        summary = result["summary"]
        saved = []

        if result["face"]["dominant_emotion"] is not None:
            store.set_modality_result("face_video", result["face"])
            saved.append("face")

        voice = result["audio"].get("emotion") or {}
        transcription = result["audio"].get("transcription") or {}
        transcript_text = transcription.get("text") if transcription.get("success") else None
        if voice.get("emotion"):
            # Emotion and transcript of THIS video are stored together; a
            # transcript is never stored next to a different clip's emotion.
            save_voice_result(voice, result["audio"].get("wav_path"), "video",
                              transcript_text=transcript_text)
            saved.append("voice")
            if transcript_text:
                saved.append("transcription")

        summary["saved_for_fusion"] = saved

        with _jobs_lock:
            _jobs[job_id].update(status="completed", progress=100.0,
                                 timeline=result["timeline"], summary=summary)
        logger.info("Video job %s completed (saved: %s)", job_id, saved)

    except Exception as e:
        logger.exception("Video processing job %s failed", job_id)
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(e)


@video_bp.route("/")
def video_page():
    """Render the Upload Video page."""
    return render_template("upload_video.html", active_page="video")


@video_bp.route("/upload", methods=["POST"])
def upload_video():
    """
    Accept a video file upload, save it to disk, and kick off
    background processing. Returns a job_id immediately.
    """
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_video_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: "
                     f"{', '.join(config.Config.ALLOWED_VIDEO_EXTENSIONS)}"
        }), 400

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(config.VIDEO_UPLOAD_DIR, unique_name)
    file.save(save_path)

    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "processing",
            "progress": 0.0,
            "timeline": None,
            "summary": None,
            "error": None,
            "video_path": save_path,
            "created_at": time.time(),
        }

    thread = threading.Thread(
        target=process_video_job, args=(job_id, save_path), daemon=True
    )
    thread.start()

    return jsonify({"job_id": job_id, "status": "processing"})


@video_bp.route("/status/<job_id>")
def job_status(job_id):
    """Poll this endpoint to check processing progress."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Invalid job_id"}), 404

    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "error": job.get("error"),
    })


@video_bp.route("/timeline/<job_id>")
def job_timeline(job_id):
    """Fetch the full emotion timeline + summary once processing completes."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Invalid job_id"}), 404

    if job["status"] != "completed":
        return jsonify({"error": "Job not completed yet", "status": job["status"]}), 400

    return jsonify({
        "timeline": job["timeline"],
        "summary": job["summary"],
    })