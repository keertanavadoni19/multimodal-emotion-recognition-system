"""
config.py
==========
Central configuration for the Multimodal Sentiment Analysis platform.
All paths, model names, and tunable parameters live here so that
routes/utils never hardcode values.
"""

import os

# ---------------------------------------------------------------------------
# Base Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
FER_MODEL_DIR = os.path.join(MODELS_DIR, "fer_model")
SER_MODEL_DIR = os.path.join(MODELS_DIR, "ser_model")
TEXT_MODEL_DIR = os.path.join(MODELS_DIR, "text_sentiment")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")

UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
VIDEO_UPLOAD_DIR = os.path.join(UPLOADS_DIR, "videos")
AUDIO_UPLOAD_DIR = os.path.join(UPLOADS_DIR, "audio")

STATIC_DIR = os.path.join(BASE_DIR, "static")

# NEW: Reports output directory (for the AI Emotion Analysis Report Generator)
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Ensure runtime directories exist at import time (safe no-ops if present)
for _dir in [MODELS_DIR, FER_MODEL_DIR, SER_MODEL_DIR, TEXT_MODEL_DIR,
             UPLOADS_DIR, VIDEO_UPLOAD_DIR, AUDIO_UPLOAD_DIR, REPORTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Flask Configuration
# ---------------------------------------------------------------------------
class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = True
    MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200 MB max upload (videos)

    UPLOAD_FOLDER_VIDEO = VIDEO_UPLOAD_DIR
    UPLOAD_FOLDER_AUDIO = AUDIO_UPLOAD_DIR

    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
    ALLOWED_AUDIO_EXTENSIONS = {"wav", "mp3", "webm", "ogg", "m4a"}

# NEW: Homepage URL used for the QR code embedded in the PDF report
APP_HOMEPAGE_URL = os.environ.get("APP_HOMEPAGE_URL", "http://127.0.0.1:5000/")

# ---------------------------------------------------------------------------
# Model Identifiers (HuggingFace hub names / local paths)
# ---------------------------------------------------------------------------
# Facial Emotion Recognition — pretrained Keras CNN (FER2013-based, 7 classes)
FER_MODEL_URL = "https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"
FER_MODEL_FILENAME = "fer2013_mini_XCEPTION.102-0.66.hdf5"
FER_MODEL_PATH = os.path.join(FER_MODEL_DIR, FER_MODEL_FILENAME)

FER_INPUT_SIZE = (64, 64)  # mini_XCEPTION expects 64x64 grayscale input

FER_EMOTION_LABELS = [
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
]

# Speech Emotion Recognition — pretrained Wav2Vec2 model fine-tuned for SER
SER_MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
# This model outputs dimensional (arousal, dominance, valence) predictions,
# which we map to discrete emotion buckets in utils/speech_emotion.py

# Text Sentiment Analysis — pretrained DistilBERT SST-2 sentiment classifier
TEXT_SENTIMENT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Face Detection — OpenCV Haar Cascade (bundled with opencv-python)
import cv2
HAAR_CASCADE_PATH = os.path.join(
    cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
)

# ---------------------------------------------------------------------------
# MediaPipe Behavioral Analysis Thresholds
# ---------------------------------------------------------------------------
EAR_BLINK_THRESHOLD = 0.21          # Eye Aspect Ratio threshold for blink detection
BLINK_CONSEC_FRAMES = 2             # Consecutive frames below threshold = 1 blink
HEAD_POSE_YAW_THRESHOLD = 20.0      # Degrees — beyond this = "looking away"
HEAD_POSE_PITCH_THRESHOLD = 15.0
SMILE_MOUTH_RATIO_THRESHOLD = 0.35  # Mouth width/height ratio for smile detection
EYE_CONTACT_YAW_LIMIT = 15.0        # Degrees within which we count as "eye contact"

# ---------------------------------------------------------------------------
# Feature Fusion Weights
# ---------------------------------------------------------------------------
FUSION_WEIGHTS = {
    "face": 0.35,
    "voice": 0.25,
    "text": 0.25,
    "behavior": 0.15,
}

UNIFIED_EMOTIONS = [
    "happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"
]

# ---------------------------------------------------------------------------
# Explainability (SHAP / LIME)
# ---------------------------------------------------------------------------
SHAP_BACKGROUND_SAMPLES = 20
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 500

# ---------------------------------------------------------------------------
# Webcam / Video Processing
# ---------------------------------------------------------------------------
WEBCAM_FRAME_SKIP = 2
VIDEO_TIMELINE_SAMPLE_RATE = 1.0
JPEG_QUALITY = 80