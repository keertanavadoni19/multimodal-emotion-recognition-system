"""
routes/behavior_routes.py
===========================
Behavioral Analysis blueprint.

Streams the shared server webcam (utils/camera.py) through MediaPipe Face
Mesh (utils/behavior_analysis.py) and accumulates per-frame metrics in a
BehaviorSession:

  - eye contact % (head facing the camera + centred irises)
  - head pose (mean / variability / movement)
  - blink count and blinks per minute of face-visible time
  - smile % (roll-invariant mouth geometry)
  - face presence %

/behavior/latest returns the current frame metrics plus the running
summary; /behavior/save stores the summary (not a single instant) for
Feature Fusion, Results and the PDF report. If too few frames contained a
face, nothing misleading is saved - the client gets a clear message.
"""

import logging
import threading
import time

from flask import Blueprint, render_template, Response, jsonify

import config
from utils import camera as cam
from utils.behavior_analysis import BehaviorAnalyzer, BehaviorSession, public_frame_result, MEDIAPIPE_ERROR
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

behavior_bp = Blueprint("behavior", __name__)

store = SessionStore()

_state_lock = threading.Lock()
_latest_frame = None
_analyzer = None
_analyzer_lock = threading.Lock()
_session = BehaviorSession()
MAX_CONSECUTIVE_READ_FAILURES = 50


def get_analyzer():
    global _analyzer
    with _analyzer_lock:
        if _analyzer is None:
            logger.info("Loading MediaPipe Face Mesh for behavioral analysis...")
            _analyzer = BehaviorAnalyzer()
    return _analyzer


def get_camera():
    return cam.open_camera()


def release_camera():
    cam.release_camera()


def record_frame_result(result):
    """Store one analyze() result (separated from the generator for tests)."""
    global _latest_frame
    with _state_lock:
        _session.add(result)
        _latest_frame = public_frame_result(result)


def current_summary():
    with _state_lock:
        summary = _session.summary()
        latest = dict(_latest_frame) if _latest_frame else None
    return summary, latest


def reset_session_state():
    global _latest_frame
    with _state_lock:
        _session.reset()
        _latest_frame = None
    with _analyzer_lock:
        if _analyzer is not None:
            _analyzer.reset()


def generate_frames():
    """Yield annotated MJPEG frames with behavioural overlays."""
    analyzer = get_analyzer()
    failures = 0
    while True:
        success, frame = cam.read_frame()
        if not success or frame is None:
            failures += 1
            if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                logger.warning("Behavior stream: camera stopped delivering frames.")
                return
            time.sleep(0.05)
            continue
        failures = 0
        result = analyzer.analyze(frame)
        record_frame_result(result)
        jpeg = cam.encode_jpeg(analyzer.draw_annotations(frame, result))
        if jpeg:
            yield cam.mjpeg_part(jpeg)


@behavior_bp.route("/")
def behavior_page():
    """Render the Behavioral Analysis page."""
    return render_template("behavior.html", active_page="behavior",
                           mediapipe_error=MEDIAPIPE_ERROR,
                           window_sec=config.BEHAVIOR_SUMMARY_WINDOW_SEC)


@behavior_bp.route("/stream")
def stream():
    """MJPEG stream endpoint with behavioral overlays."""
    try:
        get_analyzer()
    except Exception as e:
        logger.exception("Behavior analyzer unavailable")
        return jsonify({"error": str(e)}), 503
    if get_camera() is None:
        return jsonify({"error": cam.camera_status()["error"] or "Webcam unavailable"}), 503
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@behavior_bp.route("/latest")
def latest():
    """Current frame metrics + running session summary."""
    summary, frame = current_summary()
    return jsonify({
        "frame": frame,
        "summary": summary,
        "camera": cam.camera_status(),
        "mediapipe_error": MEDIAPIPE_ERROR,
        "window_sec": config.BEHAVIOR_SUMMARY_WINDOW_SEC,
    })


@behavior_bp.route("/save", methods=["POST"])
def save_snapshot():
    """
    Persist the aggregated behaviour summary for Feature Fusion, Results
    and the report. Refuses (HTTP 400) when there is not enough face data.
    """
    summary, _ = current_summary()
    if summary["status"] != "ok":
        return jsonify({"error": summary["message"], "snapshot": summary}), 400
    store.set_modality_result("behavior", summary)
    return jsonify({"status": "saved", "snapshot": summary})


@behavior_bp.route("/reset", methods=["POST"])
def reset():
    reset_session_state()
    return jsonify({"status": "behavior session reset"})


@behavior_bp.route("/stop", methods=["POST"])
def stop():
    """Release the webcam device. Collected metrics are kept until reset."""
    release_camera()
    return jsonify({"status": "camera released"})
