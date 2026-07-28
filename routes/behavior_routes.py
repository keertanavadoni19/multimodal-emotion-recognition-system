"""
routes/behavior_routes.py
===========================
Behavioral Analysis blueprint.

Streams webcam video (separate from the FER webcam stream, so the two
can run independently) and runs MediaPipe Face Mesh to compute:

  - Eye Contact (based on gaze/head yaw relative to camera)
  - Head Pose (yaw / pitch estimation via solvePnP)
  - Blink Rate (Eye Aspect Ratio over time)
  - Smile Detection (mouth width/height ratio)

Results are streamed as an annotated MJPEG feed (like webcam_routes.py)
plus a JSON polling endpoint with the current behavioral metrics and a
running blink-rate-per-minute counter.
"""

import logging
import threading
import time

import cv2
from flask import Blueprint, render_template, Response, jsonify

import config
from utils.behavior_analysis import BehaviorAnalyzer
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

behavior_bp = Blueprint("behavior", __name__)

store = SessionStore()

_state_lock = threading.Lock()
_latest_result = {
    "eye_contact": False,
    "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
    "blink_count": 0,
    "blink_rate_per_min": 0.0,
    "is_smiling": False,
    "face_detected": False,
    "timestamp": None,
}

_camera = None
_camera_lock = threading.Lock()
_analyzer = None
_session_start_time = None


def get_analyzer():
    global _analyzer
    if _analyzer is None:
        logger.info("Loading MediaPipe Face Mesh for behavioral analysis...")
        _analyzer = BehaviorAnalyzer()
    return _analyzer


def get_camera():
    global _camera
    with _camera_lock:
        if _camera is None or not _camera.isOpened():
            _camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            _camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return _camera


def release_camera():
    global _camera
    with _camera_lock:
        if _camera is not None:
            _camera.release()
            _camera = None


def generate_frames():
    """Yield annotated MJPEG frames with behavioral overlays (face mesh dots,
    head pose axis, eye contact indicator, smile status)."""
    global _session_start_time

    analyzer = get_analyzer()
    camera = get_camera()

    if _session_start_time is None:
        _session_start_time = time.time()
        analyzer.reset_blink_counter()

    while True:
        if camera is None or not camera.isOpened():
            camera = get_camera()
            time.sleep(0.5)
            continue

        success, frame = camera.read()
        if not success:
            time.sleep(0.1)
            continue

        result = analyzer.analyze(frame)
        annotated_frame = analyzer.draw_annotations(frame, result)

        elapsed_minutes = max((time.time() - _session_start_time) / 60.0, 1e-6)
        blink_rate = round(analyzer.total_blinks / elapsed_minutes, 1)

        with _state_lock:
            _latest_result.update({
                "eye_contact": result["eye_contact"],
                "head_pose": result["head_pose"],
                "blink_count": analyzer.total_blinks,
                "blink_rate_per_min": blink_rate,
                "is_smiling": result["is_smiling"],
                "face_detected": result["face_detected"],
                "timestamp": time.time(),
            })

        ret, buffer = cv2.imencode(
            ".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@behavior_bp.route("/")
def behavior_page():
    """Render the Behavioral Analysis page."""
    return render_template("behavior.html", active_page="behavior")


@behavior_bp.route("/stream")
def stream():
    """MJPEG stream endpoint with behavioral overlays."""
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@behavior_bp.route("/latest")
def latest():
    """JSON polling endpoint for current behavioral metrics."""
    with _state_lock:
        return jsonify(dict(_latest_result))


@behavior_bp.route("/save", methods=["POST"])
def save_snapshot():
    """
    Persist the current behavioral snapshot into the shared SessionStore
    so it can be used later by Feature Fusion + Explainability.
    Called by the frontend when the user clicks "Capture Behavior Snapshot".
    """
    with _state_lock:
        snapshot = dict(_latest_result)

    store.set_modality_result("behavior", snapshot)
    return jsonify({"status": "saved", "snapshot": snapshot})


@behavior_bp.route("/stop", methods=["POST"])
def stop():
    """Release the webcam device and reset the session timer."""
    global _session_start_time
    release_camera()
    _session_start_time = None
    return jsonify({"status": "camera released"})