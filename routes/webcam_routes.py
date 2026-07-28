"""
routes/webcam_routes.py
========================
Live Webcam Analysis blueprint.

Opens the server-side webcam (via OpenCV), detects faces frame-by-frame,
runs the pretrained FER model on each detected face, draws a bounding box
+ label + confidence, and streams the result to the browser as an
MJPEG stream (multipart/x-mixed-replace) — the standard, reliable way to
show a "live" annotated video feed in a browser without WebRTC complexity.

Also exposes a JSON endpoint that returns the latest prediction so the
frontend can update charts/progress bars in real time alongside the video.
"""

import logging
import threading
import time

import cv2
from flask import Blueprint, render_template, Response, jsonify

import config
from utils.face_emotion import FaceEmotionDetector

logger = logging.getLogger(__name__)

webcam_bp = Blueprint("webcam", __name__)

# ---------------------------------------------------------------------------
# Shared state between the MJPEG generator and the JSON polling endpoint.
# Protected with a lock since Flask's dev server is threaded.
# ---------------------------------------------------------------------------
_state_lock = threading.Lock()
_latest_result = {
    "emotion": None,
    "confidence": 0.0,
    "probabilities": {},
    "face_detected": False,
    "timestamp": None,
}

_camera = None
_camera_lock = threading.Lock()
_detector = None


def get_detector():
    """Lazily instantiate the FER detector (loads the Keras model once)."""
    global _detector
    if _detector is None:
        logger.info("Loading Facial Emotion Recognition model...")
        _detector = FaceEmotionDetector()
        logger.info("FER model loaded.")
    return _detector


def get_camera():
    """Lazily open the webcam (index 0). Reused across requests."""
    global _camera
    with _camera_lock:
        if _camera is None or not _camera.isOpened():
            _camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW = fast open on Windows
            _camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not _camera.isOpened():
                logger.error("Could not open webcam (index 0).")
    return _camera


def release_camera():
    """Release the webcam device cleanly."""
    global _camera
    with _camera_lock:
        if _camera is not None:
            _camera.release()
            _camera = None


def generate_frames():
    """
    Generator that yields JPEG-encoded frames annotated with face
    bounding box + emotion label + confidence, formatted as an MJPEG
    multipart stream.
    """
    detector = get_detector()
    camera = get_camera()
    frame_count = 0

    while True:
        if camera is None or not camera.isOpened():
            camera = get_camera()
            time.sleep(0.5)
            continue

        success, frame = camera.read()
        if not success:
            logger.warning("Failed to read frame from webcam.")
            time.sleep(0.1)
            continue

        frame_count += 1

        # Skip frames for performance (config.WEBCAM_FRAME_SKIP)
        run_inference = (frame_count % config.WEBCAM_FRAME_SKIP == 0)

        annotated_frame = frame.copy()

        if run_inference:
            result = detector.predict(frame)

            with _state_lock:
                _latest_result["emotion"] = result["emotion"]
                _latest_result["confidence"] = result["confidence"]
                _latest_result["probabilities"] = result["probabilities"]
                _latest_result["face_detected"] = result["face_detected"]
                _latest_result["timestamp"] = time.time()

            annotated_frame = detector.draw_annotations(annotated_frame, result)
        else:
            # Reuse last known box/label on skipped frames so the video
            # doesn't flicker between "no annotation" and "annotation"
            with _state_lock:
                last = dict(_latest_result)
            if last.get("face_detected"):
                annotated_frame = detector.draw_annotations(
                    annotated_frame,
                    {
                        "face_detected": True,
                        "emotion": last["emotion"],
                        "confidence": last["confidence"],
                        "bbox": detector.last_bbox,
                    },
                )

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


@webcam_bp.route("/")
def webcam_page():
    """Render the Live Webcam Analysis page."""
    return render_template("webcam.html", active_page="webcam")


@webcam_bp.route("/stream")
def stream():
    """MJPEG video stream endpoint, used as the `src` of an <img> tag."""
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@webcam_bp.route("/latest")
def latest():
    """
    JSON polling endpoint — frontend calls this every ~500ms to update
    the emotion label, confidence bar, and live probability chart
    without needing to decode the video stream itself.
    """
    with _state_lock:
        return jsonify(dict(_latest_result))


@webcam_bp.route("/stop", methods=["POST"])
def stop():
    """Release the webcam device (called when user navigates away)."""
    release_camera()
    return jsonify({"status": "camera released"})