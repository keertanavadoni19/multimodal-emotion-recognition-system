"""
routes/video_routes.py
========================
Upload Video blueprint.

Lets the user upload an .mp4 (or other supported video), processes it
frame-by-frame (sampled at config.VIDEO_TIMELINE_SAMPLE_RATE fps) using
the same pretrained FER model as the live webcam module, and returns an
emotion timeline (per-timestamp emotion + confidence) that the frontend
renders as a Chart.js line/area chart.

Processing runs in a background thread so the upload request returns
immediately with a job_id; the frontend polls /video/status/<job_id>
until processing completes, then fetches /video/timeline/<job_id>.
"""

import os
import time
import uuid
import logging
import threading

import cv2
from flask import Blueprint, render_template, request, jsonify
from werkzeug.utils import secure_filename

import config
from utils.face_emotion import FaceEmotionDetector
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

video_bp = Blueprint("video", __name__)

# ---------------------------------------------------------------------------
# In-memory job store: job_id -> {status, progress, timeline, error}
# ---------------------------------------------------------------------------
_jobs_lock = threading.Lock()
_jobs = {}

_detector = None
_detector_lock = threading.Lock()

store = SessionStore()  # shared, persistent-per-run result store (see utils/session_store.py)


def get_detector():
    global _detector
    with _detector_lock:
        if _detector is None:
            logger.info("Loading FER model for video processing...")
            _detector = FaceEmotionDetector()
    return _detector


def allowed_video_file(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in config.Config.ALLOWED_VIDEO_EXTENSIONS


def process_video_job(job_id, video_path):
    """
    Background worker: reads the uploaded video, samples frames at
    VIDEO_TIMELINE_SAMPLE_RATE, runs FER on each sampled frame, and
    builds a timeline of {timestamp_sec, emotion, confidence, probabilities}.
    """
    detector = get_detector()

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0

        sample_interval_frames = max(1, int(fps / config.VIDEO_TIMELINE_SAMPLE_RATE))

        timeline = []
        frame_idx = 0
        emotion_counts = {}

        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_idx % sample_interval_frames == 0:
                result = detector.predict(frame)
                timestamp_sec = round(frame_idx / fps, 2)

                entry = {
                    "timestamp_sec": timestamp_sec,
                    "face_detected": result["face_detected"],
                    "emotion": result["emotion"] if result["face_detected"] else None,
                    "confidence": result["confidence"] if result["face_detected"] else 0.0,
                    "probabilities": result["probabilities"],
                }
                timeline.append(entry)

                if result["face_detected"]:
                    emotion_counts[result["emotion"]] = (
                        emotion_counts.get(result["emotion"], 0) + 1
                    )

                with _jobs_lock:
                    _jobs[job_id]["progress"] = round(
                        (frame_idx / total_frames) * 100, 1
                    ) if total_frames > 0 else 0

            frame_idx += 1

        cap.release()

        # Determine dominant emotion across the whole video
        dominant_emotion = None
        if emotion_counts:
            dominant_emotion = max(emotion_counts, key=emotion_counts.get)

        summary = {
            "duration_sec": round(duration_sec, 2),
            "total_sampled_frames": len(timeline),
            "dominant_emotion": dominant_emotion,
            "emotion_distribution": emotion_counts,
        }

        with _jobs_lock:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["progress"] = 100.0
            _jobs[job_id]["timeline"] = timeline
            _jobs[job_id]["summary"] = summary

        # Persist face modality result into the shared session store for fusion
        store.set_modality_result("face_video", {
            "dominant_emotion": dominant_emotion,
            "emotion_distribution": emotion_counts,
            "timeline": timeline,
        })

        logger.info("Video job %s completed: %s", job_id, summary)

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