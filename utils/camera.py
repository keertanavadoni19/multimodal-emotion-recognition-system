"""
utils/camera.py
=================
Cross-platform server-side webcam access for the dashboard pages
(Live Webcam + Behavioral Analysis).

Previously both routes hard-coded ``cv2.VideoCapture(0, cv2.CAP_DSHOW)``.
CAP_DSHOW (DirectShow) only exists on Windows, so on Linux/macOS the camera
silently failed to open and the stream generators looped forever.

This module:
  * picks an ordered list of capture backends for the current OS
    (Windows: DSHOW -> MSMF -> ANY, macOS: AVFOUNDATION -> ANY,
    Linux: V4L2 -> ANY), overridable with MERS_CAMERA_BACKENDS;
  * verifies that a backend really delivers frames before accepting it;
  * shares ONE capture device between the two pages (opening the same
    device twice fails on most Windows drivers);
  * never gets used by the Unity API, which receives frames from the client.
"""

import logging
import platform
import threading
import time

import cv2

import config

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_capture = None
_backend_name = None
_last_error = None


def _backend_candidates():
    """Return [(name, cv2_constant), ...] in the order they should be tried."""
    override = [b.strip().upper() for b in config.CAMERA_BACKENDS.split(",") if b.strip()]
    if override:
        names = override
    else:
        system = platform.system()
        if system == "Windows":
            names = ["DSHOW", "MSMF", "ANY"]
        elif system == "Darwin":
            names = ["AVFOUNDATION", "ANY"]
        else:
            names = ["V4L2", "ANY"]

    candidates = []
    for name in names:
        const = getattr(cv2, f"CAP_{name}", None)
        if const is None:
            logger.debug("OpenCV build has no CAP_%s backend; skipping", name)
            continue
        candidates.append((name, const))
    if not any(n == "ANY" for n, _ in candidates):
        candidates.append(("ANY", cv2.CAP_ANY))
    return candidates


def _try_open(index, backend_name, backend_const, warmup_reads=5):
    cap = cv2.VideoCapture(index, backend_const)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_FRAME_HEIGHT)
    # Some drivers report "opened" but never deliver a frame: verify.
    for _ in range(warmup_reads):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            logger.info("Opened camera %s with backend %s", index, backend_name)
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def open_camera(index=None):
    """
    Return an opened, frame-delivering cv2.VideoCapture, or None if no
    backend could open the device. Reuses the already-open device.
    """
    global _capture, _backend_name, _last_error
    index = config.CAMERA_INDEX if index is None else index
    with _lock:
        if _capture is not None and _capture.isOpened():
            return _capture
        _capture = None
        tried = []
        for name, const in _backend_candidates():
            tried.append(name)
            try:
                cap = _try_open(index, name, const)
            except Exception as e:  # pragma: no cover - driver specific
                logger.warning("Camera backend %s raised: %s", name, e)
                cap = None
            if cap is not None:
                _capture, _backend_name, _last_error = cap, name, None
                return _capture
        _last_error = (
            f"Could not open webcam index {index} (tried backends: {', '.join(tried)}). "
            "Check that a camera is connected and not in use by another application, "
            "or set MERS_CAMERA_INDEX / MERS_CAMERA_BACKENDS."
        )
        logger.error(_last_error)
        return None


def read_frame():
    """Read one frame from the shared camera. Returns (ok, frame)."""
    with _lock:
        cap = _capture
        if cap is None or not cap.isOpened():
            return False, None
        return cap.read()


def release_camera():
    """Release the shared camera device (safe to call repeatedly)."""
    global _capture, _backend_name
    with _lock:
        if _capture is not None:
            try:
                _capture.release()
            finally:
                _capture = None
                _backend_name = None
                logger.info("Camera released")


def camera_status():
    with _lock:
        return {
            "open": _capture is not None and _capture.isOpened(),
            "backend": _backend_name,
            "error": _last_error,
        }


def encode_jpeg(frame):
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
    return buffer.tobytes() if ok else None


def mjpeg_part(jpeg_bytes):
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
