"""
routes/webcam_routes.py
========================
Live Webcam Analysis blueprint.

Opens the server-side webcam (cross-platform, see utils/camera.py), detects
faces frame-by-frame, runs the pretrained FER model on each detected face,
draws a bounding box + label + confidence, and streams the result to the
browser as an MJPEG stream (multipart/x-mixed-replace).

Live predictions are now also AGGREGATED over a rolling window
(config.WEBCAM_RESULT_WINDOW_SEC) and saved into the SessionStore under
"face_webcam" so that Feature Fusion, the Results page and the PDF report
can use live webcam results (previously they were only displayed).
"""

import collections
import logging
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, render_template, Response, jsonify

import config
from utils import camera as cam
from utils import model_registry
from utils.face_emotion import summarize_face_timeline
from utils.session_store import SessionStore

logger = logging.getLogger(__name__)

webcam_bp = Blueprint("webcam", __name__)

store = SessionStore()

_state_lock = threading.Lock()
_latest_result = {
    "emotion": None,
    "confidence": 0.0,
    "probabilities": {},
    "face_detected": False,
    "timestamp": None,
}
_history = collections.deque(maxlen=config.WEBCAM_TIMELINE_MAX_POINTS)
_session_start = None
_last_store_write = 0.0
STORE_WRITE_INTERVAL_SEC = 1.0
MAX_CONSECUTIVE_READ_FAILURES = 50


def get_detector():
    """Shared, lazily-loaded FER detector (also used by explain/report routes)."""
    return model_registry.get_face_detector()


def get_camera():
    """Open (or reuse) the shared server webcam. Returns None if unavailable."""
    return cam.open_camera()


def release_camera():
    cam.release_camera()


def _window_entries(now):
    if config.WEBCAM_RESULT_WINDOW_SEC <= 0:
        return list(_history)
    cutoff = now - config.WEBCAM_RESULT_WINDOW_SEC
    return [h for h in _history if h["timestamp"] >= cutoff]


def record_prediction(result, now=None, force_store=False):
    """
    Update the live state + rolling history and (throttled) persist the
    aggregated live result for fusion. Separated from the generator so it
    can be unit-tested without a camera.
    """
    global _last_store_write, _session_start
    now = time.time() if now is None else now
    with _state_lock:
        if _session_start is None:
            _session_start = now
        _latest_result.update({
            "emotion": result["emotion"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "face_detected": result["face_detected"],
            "timestamp": now,
        })
        _history.append({
            "timestamp": now,
            "timestamp_sec": round(now - _session_start, 2),
            "face_detected": bool(result["face_detected"]),
            "emotion": result["emotion"] if result["face_detected"] else None,
            "confidence": result["confidence"] if result["face_detected"] else 0.0,
            "probabilities": result["probabilities"] if result["face_detected"] else {},
        })
        should_store = force_store or (now - _last_store_write) >= STORE_WRITE_INTERVAL_SEC
        entries = _window_entries(now) if should_store else None
        if should_store:
            _last_store_write = now

    if should_store:
        return save_live_summary(entries)
    return None


def save_live_summary(entries=None):
    """Store the aggregated live webcam result (only if a face was seen)."""
    if entries is None:
        with _state_lock:
            entries = _window_entries(time.time())
    summary = summarize_face_timeline(entries, source="webcam")
    if summary["dominant_emotion"] is None:
        # No face in the window: do NOT overwrite older valid data with an
        # empty result - fusion simply won't get a fresh webcam result.
        return None
    summary["window_sec"] = config.WEBCAM_RESULT_WINDOW_SEC
    store.set_modality_result("face_webcam", summary)
    return summary


def reset_live_state():
    global _session_start, _last_store_write
    with _state_lock:
        _history.clear()
        _session_start = None
        _last_store_write = 0.0
        _latest_result.update({"emotion": None, "confidence": 0.0, "probabilities": {},
                               "face_detected": False, "timestamp": None})


def _message_frame(text):
    img = np.zeros((config.CAMERA_FRAME_HEIGHT, config.CAMERA_FRAME_WIDTH, 3), dtype=np.uint8)
    cv2.putText(img, text, (20, config.CAMERA_FRAME_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)
    return cam.encode_jpeg(img)


def generate_frames():
    """Yield annotated MJPEG frames from the shared camera."""
    detector = get_detector()
    frame_count = 0
    failures = 0
    last_result = None

    while True:
        success, frame = cam.read_frame()
        if not success or frame is None:
            failures += 1
            if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                logger.warning("Webcam stopped delivering frames; ending stream.")
                msg = _message_frame("Camera stopped / unavailable")
                if msg:
                    yield cam.mjpeg_part(msg)
                return
            time.sleep(0.05)
            continue
        failures = 0
        frame_count += 1
        annotated = frame.copy()

        if frame_count % config.WEBCAM_FRAME_SKIP == 0 or last_result is None:
            last_result = detector.predict(frame, cache=True)
            record_prediction(last_result)

        if last_result and last_result.get("face_detected"):
            annotated = detector.draw_annotations(annotated, last_result)

        jpeg = cam.encode_jpeg(annotated)
        if jpeg:
            yield cam.mjpeg_part(jpeg)


@webcam_bp.route("/")
def webcam_page():
    """Render the Live Webcam Analysis page."""
    return render_template("webcam.html", active_page="webcam")


@webcam_bp.route("/stream")
def stream():
    """MJPEG video stream endpoint, used as the `src` of an <img> tag."""
    if get_camera() is None:
        status = cam.camera_status()
        return jsonify({"error": status["error"] or "Webcam unavailable"}), 503
    try:
        get_detector()
    except Exception as e:
        logger.exception("FER model failed to load")
        return jsonify({"error": f"Facial emotion model unavailable: {e}"}), 503
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@webcam_bp.route("/latest")
def latest():
    """JSON polling endpoint with the latest prediction."""
    with _state_lock:
        data = dict(_latest_result)
    data["camera"] = cam.camera_status()
    data["saved_for_fusion"] = store.has("face_webcam")
    return jsonify(data)


@webcam_bp.route("/save", methods=["POST"])
def save():
    """Explicitly save the current rolling-window webcam result for fusion."""
    summary = save_live_summary()
    if summary is None:
        return jsonify({"error": "No face has been detected in the recent webcam window."}), 400
    return jsonify({"status": "saved", "result": {k: v for k, v in summary.items() if k != "timeline"}})


@webcam_bp.route("/status")
def status():
    return jsonify(cam.camera_status())


@webcam_bp.route("/stop", methods=["POST"])
def stop():
    """Release the webcam device (called when user navigates away)."""
    save_live_summary()
    release_camera()
    return jsonify({"status": "camera released"})
