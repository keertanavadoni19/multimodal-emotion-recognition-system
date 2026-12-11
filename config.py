"""
config.py
==========
Central configuration for the Multimodal Sentiment Analysis platform.
All paths, model names, and tunable parameters live here so that
routes/utils never hardcode values.
"""

import os

# This app only uses the PyTorch transformers models. Without this,
# transformers tries to import its TensorFlow classes (e.g. when SHAP probes
# a model), which fails with TensorFlow 2.16 / Keras 3 and broke text SHAP.
# Must be set before transformers is imported, so it lives here.
os.environ.setdefault("USE_TF", "0")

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
def _env_flag(name, default=False):
    """Read a boolean flag from the environment ("1", "true", "yes", "on")."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Debug mode is OFF by default. Enable explicitly for local development with
#   set FLASK_DEBUG=1   (Windows cmd)   /   $env:FLASK_DEBUG="1"  (PowerShell)
DEBUG_MODE = _env_flag("FLASK_DEBUG", False)
SERVER_HOST = os.environ.get("MERS_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("MERS_PORT", "5000"))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = DEBUG_MODE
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
FER_MODEL_URL = "https://raw.githubusercontent.com/oarriaga/face_classification/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"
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
# Smile detection (see utils/behavior_analysis.py). The old width/HEIGHT
# ratio was almost always > 0.35 (a closed mouth has a tiny height), so
# nearly every frame was reported as "smiling". Smiles are now detected from
# scale-invariant geometry in a head-roll-aligned face frame:
#   width_ratio  = mouth width / inter-ocular (outer eye corner) distance
#   corner_lift  = how far the mouth corners sit ABOVE the lip midline,
#                  divided by inter-ocular distance (positive = raised)
SMILE_WIDTH_RATIO_THRESHOLD = 0.62   # absolute fallback for a wide (smiling) mouth
SMILE_WIDTH_GAIN_OVER_BASELINE = 1.08  # >= 8% wider than this user's neutral baseline
SMILE_CORNER_LIFT_THRESHOLD = 0.02   # corners raised above the lip midline
SMILE_BASELINE_FRAMES = 30           # frames used to learn the neutral mouth width
EYE_CONTACT_YAW_LIMIT = 15.0        # Degrees within which we count as "eye contact"

# Behaviour session summary: only data from the last N seconds goes into
# the saved snapshot (0 = everything since the camera started).
BEHAVIOR_SUMMARY_WINDOW_SEC = 60
BEHAVIOR_MIN_FACE_FRAMES = 10        # fewer face frames -> snapshot is "insufficient data"

# ---------------------------------------------------------------------------
# Speech Emotion: dimensional -> categorical mapping
# ---------------------------------------------------------------------------
# The audeering model returns (arousal, dominance, valence) in roughly [0, 1].
# We convert these REAL model outputs to a distribution over the 7 unified
# emotions with a softmax over (negative) distances to emotion prototypes in
# A/D/V space. Prototypes follow Mehrabian & Russell's PAD ratings, shrunk
# toward the centre because the MSP-Podcast model's outputs are compressed.
# This is a documented heuristic, not a trained 7-class classifier.
SER_PROTOTYPE_SHRINK = 0.6
SER_SOFTMAX_TEMPERATURE = 0.08
SER_PAD_PROTOTYPES = {          # (pleasure/valence, arousal, dominance) in [-1, 1]
    "happy":    (0.81, 0.51, 0.46),
    "surprise": (0.40, 0.67, -0.13),
    "angry":    (-0.51, 0.59, 0.25),
    "fear":     (-0.64, 0.60, -0.43),
    "disgust":  (-0.60, 0.35, 0.11),
    "sad":      (-0.63, -0.27, -0.33),
    "neutral":  (0.0, 0.0, 0.0),
}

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
# Server-side webcam (dashboard only - the Unity API never opens it).
CAMERA_INDEX = int(os.environ.get("MERS_CAMERA_INDEX", "0"))
# Optional comma-separated backend override, e.g. "DSHOW,MSMF" or "V4L2".
CAMERA_BACKENDS = os.environ.get("MERS_CAMERA_BACKENDS", "")
CAMERA_FRAME_WIDTH = 640
CAMERA_FRAME_HEIGHT = 480

# Live webcam results are aggregated over this rolling window and saved for fusion.
WEBCAM_RESULT_WINDOW_SEC = 30
WEBCAM_TIMELINE_MAX_POINTS = 300

WEBCAM_FRAME_SKIP = 2
VIDEO_TIMELINE_SAMPLE_RATE = 1.0
JPEG_QUALITY = 80

# ---------------------------------------------------------------------------
# Fusion: modality freshness
# ---------------------------------------------------------------------------
# Results older than this are ignored by fusion (0 = never expire).
FUSION_MAX_RESULT_AGE_SEC = int(os.environ.get("MERS_FUSION_MAX_AGE_SEC", "0"))

# ---------------------------------------------------------------------------
# Unity / external client REST API (routes/api_routes.py)
# ---------------------------------------------------------------------------
# If set, every /api/v1 request must send the header  X-API-Key: <value>
API_KEY = os.environ.get("MERS_API_KEY", "")
API_MAX_IMAGE_BYTES = 8 * 1024 * 1024
API_MAX_AUDIO_BYTES = 25 * 1024 * 1024
API_MAX_TEXT_CHARS = 2000
API_SESSION_TTL_SEC = 60 * 60
API_MAX_SESSIONS = 200
