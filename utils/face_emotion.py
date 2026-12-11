"""
utils/face_emotion.py
=======================
Facial Emotion Recognition (FER) module.

Wraps:
  - OpenCV Haar Cascade for face detection (fast, CPU-friendly, no extra
    downloads needed — bundled with opencv-python)
  - A pretrained Keras mini_XCEPTION CNN (FER2013-trained, 7 emotions)
    for emotion classification on each detected face

Used by:
  - routes/webcam_routes.py  (live webcam stream)
  - routes/video_routes.py   (uploaded video frame-by-frame processing)
  - routes/explain_routes.py (LIME explanation on the last captured face)
"""

import logging
import os
import threading

import cv2
import numpy as np
from tensorflow.keras.models import load_model

import config

logger = logging.getLogger(__name__)


class FaceEmotionDetector:
    """
    Loads the pretrained mini_XCEPTION FER model once and exposes:
      - predict(frame): detect face(s), classify emotion, return structured dict
      - draw_annotations(frame, result): draw bounding box + label + confidence
      - last_face_crop / last_bbox: cached for reuse by Explainability
    """

    def __init__(self):
        # ---- Face detector (Haar Cascade, bundled with OpenCV) ----
        self.face_cascade = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
        if self.face_cascade.empty():
            raise RuntimeError(
                f"Could not load Haar Cascade from {config.HAAR_CASCADE_PATH}"
            )

        # ---- FER Keras model ----
        if not os.path.exists(config.FER_MODEL_PATH):
            raise FileNotFoundError(
                f"FER model not found at {config.FER_MODEL_PATH}. "
                f"Run `python download_models.py` first."
            )

        logger.info("Loading Keras FER model from %s", config.FER_MODEL_PATH)
        self.model = load_model(config.FER_MODEL_PATH, compile=False)
        self.input_size = config.FER_INPUT_SIZE  # (64, 64)
        self.labels = config.FER_EMOTION_LABELS

        # Cache for Explainability (last successfully detected face)
        self.last_face_crop = None       # grayscale 64x64 np.array
        self.last_bbox = None            # (x, y, w, h) in original frame coords
        self.last_probabilities = None
        self.last_timestamp = None

        # One detector instance is shared by the webcam stream, video jobs
        # and the Unity API; Haar detection + Keras inference are not
        # guaranteed thread-safe, so serialize them.
        self._lock = threading.RLock()

    # -------------------------------------------------------------------
    def _detect_largest_face(self, frame):
        """
        Detect faces in a BGR frame using Haar Cascade. Returns the
        bounding box (x, y, w, h) of the LARGEST detected face, or None.
        Using the largest face keeps behavior stable when multiple
        people are in frame (focuses on whoever is closest/primary).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improves detection under uneven lighting

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        if len(faces) == 0:
            return None, gray

        # Pick the largest face by area
        largest = max(faces, key=lambda f: f[2] * f[3])
        return largest, gray

    # -------------------------------------------------------------------
    def predict(self, frame, cache=True):
        """
        Run full FER pipeline on a single BGR frame (as returned by
        cv2.VideoCapture.read()).

        cache=True stores the face crop for SHAP/LIME (live webcam). The
        Unity API and video jobs pass cache=False so they never overwrite
        the dashboard's captured face.

        Returns:
            {
                "face_detected": bool,
                "bbox": (x, y, w, h) or None,
                "emotion": str or None,
                "confidence": float,
                "probabilities": {emotion: prob, ...}
            }
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError("Empty frame")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        with self._lock:
            return self._predict_locked(frame, cache)

    def _predict_locked(self, frame, cache):
        bbox, gray_full = self._detect_largest_face(frame)

        if bbox is None:
            return {
                "face_detected": False,
                "bbox": None,
                "emotion": None,
                "confidence": 0.0,
                "probabilities": {},
            }

        x, y, w, h = bbox
        face_roi = gray_full[y:y + h, x:x + w]

        try:
            face_resized = cv2.resize(face_roi, self.input_size, interpolation=cv2.INTER_AREA)
        except Exception as e:
            logger.warning("Face resize failed: %s", e)
            return {
                "face_detected": False,
                "bbox": None,
                "emotion": None,
                "confidence": 0.0,
                "probabilities": {},
            }

        # Normalize to [0, 1] and reshape to (1, 64, 64, 1) for the CNN
        face_normalized = face_resized.astype("float32") / 255.0
        face_input = np.expand_dims(face_normalized, axis=(0, -1))

        preds = self.model.predict(face_input, verbose=0)[0]  # shape: (7,)
        probabilities = {
            label: round(float(prob), 4) for label, prob in zip(self.labels, preds)
        }

        top_idx = int(np.argmax(preds))
        emotion = self.labels[top_idx]
        confidence = round(float(preds[top_idx]), 4)

        # Cache for Explainability (dashboard webcam only)
        if cache:
            import time as _time
            self.last_face_crop = face_resized.copy()
            self.last_bbox = bbox
            self.last_probabilities = probabilities
            self.last_timestamp = _time.time()

        return {
            "face_detected": True,
            "bbox": (int(x), int(y), int(w), int(h)),
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": probabilities,
        }

    # -------------------------------------------------------------------
    def draw_annotations(self, frame, result):
        """
        Draw a bounding box, emotion label, and confidence percentage
        onto a copy of the given frame. Returns the annotated frame.
        Safe to call even if result['face_detected'] is False (no-op).
        """
        annotated = frame

        if not result.get("face_detected") or result.get("bbox") is None:
            return annotated

        x, y, w, h = result["bbox"]
        emotion = result.get("emotion", "unknown")
        confidence = result.get("confidence", 0.0)

        # Color-code the box by emotion valence for a nicer dashboard look
        color_map = {
            "happy": (0, 200, 0),
            "surprise": (0, 200, 200),
            "neutral": (200, 200, 200),
            "sad": (200, 100, 0),
            "angry": (0, 0, 220),
            "fear": (150, 0, 150),
            "disgust": (0, 140, 90),
        }
        color = color_map.get(emotion, (255, 255, 255))

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        label = f"{emotion.upper()} ({confidence * 100:.1f}%)"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        # Background rectangle for label readability
        cv2.rectangle(
            annotated,
            (x, max(0, y - text_h - 12)),
            (x + text_w + 8, y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x + 4, max(15, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0) if sum(color) > 400 else (255, 255, 255),
            2,
        )

        return annotated

    # -------------------------------------------------------------------
    def predict_from_face_crop(self, face_crop_gray_64x64):
        """
        Run just the classification step on an already-cropped,
        already-resized 64x64 grayscale face image. Used by the LIME
        explainability wrapper, which perturbs the image and needs to
        re-run classification many times without re-detecting a face.
        """
        face_normalized = face_crop_gray_64x64.astype("float32") / 255.0
        face_input = np.expand_dims(face_normalized, axis=(0, -1))
        with self._lock:
            preds = self.model.predict(face_input, verbose=0)[0]
        return preds

    # -------------------------------------------------------------------
    def predict_batch_from_face_crops(self, crops, batch_size=128):
        """
        Classify a batch of 64x64 grayscale face crops (pixel range 0-255)
        in ONE model call. Accepts shape (N, 64, 64) or (N, 64, 64, 1).
        Returns an (N, 7) probability array.

        Used by SHAP/LIME: they evaluate hundreds of perturbed faces, and a
        single batched predict is ~50x faster than one predict per image.
        """
        x = np.asarray(crops, dtype="float32")
        if x.ndim == 3:
            x = x[..., np.newaxis]
        expected = (self.input_size[1], self.input_size[0], 1)
        if x.ndim != 4 or x.shape[1:] != expected:
            raise ValueError(f"Expected face crops of shape (N, 64, 64[, 1]), got {x.shape}")
        x = x / 255.0
        with self._lock:
            preds = self.model.predict(x, batch_size=batch_size, verbose=0)
        return np.asarray(preds, dtype="float64")


def decode_image_bytes(data: bytes):
    """Decode JPEG/PNG/BMP bytes into a BGR numpy image, or None if invalid."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def summarize_face_timeline(timeline, source):
    """
    Aggregate per-frame FER results into the schema stored for fusion,
    results page and the PDF report.

    timeline: list of {"timestamp": unix_sec or None, "timestamp_sec": float,
                       "face_detected": bool, "emotion": str|None,
                       "confidence": float, "probabilities": {...}}
    Returns a dict, or None when no frame contained a face.
    """
    import time as _time

    face_frames = [t for t in timeline if t.get("face_detected") and t.get("probabilities")]
    emotion_counts = {}
    sums = {e: 0.0 for e in config.FER_EMOTION_LABELS}
    for t in face_frames:
        emotion_counts[t["emotion"]] = emotion_counts.get(t["emotion"], 0) + 1
        for e in sums:
            sums[e] += float(t["probabilities"].get(e, 0.0))

    if not face_frames:
        mean_probs = {}
        dominant = None
    else:
        mean_probs = {e: round(v / len(face_frames), 4) for e, v in sums.items()}
        dominant = max(mean_probs, key=mean_probs.get)

    return {
        "source": source,
        "dominant_emotion": dominant,
        "confidence": mean_probs.get(dominant, 0.0) if dominant else 0.0,
        "emotion_distribution": emotion_counts,
        "mean_probabilities": mean_probs,
        "frames_analyzed": len(timeline),
        "face_frames": len(face_frames),
        "face_detection_rate": round(len(face_frames) / len(timeline), 3) if timeline else 0.0,
        "timeline": timeline,
        "updated_at": _time.time(),
    }
