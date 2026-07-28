"""
download_models.py
===================
One-time setup script that downloads all pretrained models used by the
platform, so the Flask app never has to download anything mid-demo.

Run this ONCE before your first `python app.py`:

    python download_models.py

It will:
  1. Download the FER (facial emotion) Keras model (~1 MB) from GitHub.
  2. Pre-download and cache the Wav2Vec2 Speech Emotion Recognition model
     from HuggingFace (~1.2 GB).
  3. Pre-download and cache the DistilBERT text sentiment model (~260 MB).
  4. Write models/labels.json with all label mappings used across modules.

Total download size: ~1.5 GB (first run only). Requires internet access.
"""

import os
import sys
import json
import requests
from tqdm import tqdm

import config


def download_file(url: str, dest_path: str, description: str):
    """Download a file from a URL with a progress bar, skip if already present."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[SKIP] {description} already exists at {dest_path}")
        return

    print(f"[DOWNLOAD] {description}")
    print(f"           From: {url}")
    print(f"           To:   {dest_path}")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(dest_path, "wb") as f, tqdm(
            total=total_size, unit="B", unit_scale=True, desc=description
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        print(f"[OK] Downloaded {description}\n")
    except Exception as e:
        print(f"[ERROR] Failed to download {description}: {e}")
        print("        You can manually download it and place it at the path above.")
        sys.exit(1)


def download_fer_model():
    """Download the mini_XCEPTION FER2013 Keras model."""
    download_file(
        url=config.FER_MODEL_URL,
        dest_path=config.FER_MODEL_PATH,
        description="Facial Emotion Recognition model (mini_XCEPTION, FER2013)",
    )


def download_ser_model():
    """
    Pre-download the Wav2Vec2 Speech Emotion Recognition model + processor
    from HuggingFace into the local transformers cache. We point the cache
    at models/ser_model so everything stays inside the project folder.
    """
    print(f"[DOWNLOAD] Speech Emotion Recognition model: {config.SER_MODEL_NAME}")
    print("           This is ~1.2 GB and may take several minutes on first run.")

    os.environ["HF_HOME"] = config.SER_MODEL_DIR
    os.environ["TRANSFORMERS_CACHE"] = config.SER_MODEL_DIR

    from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification

    try:
        Wav2Vec2Processor.from_pretrained(
            config.SER_MODEL_NAME, cache_dir=config.SER_MODEL_DIR
        )
        Wav2Vec2ForSequenceClassification.from_pretrained(
            config.SER_MODEL_NAME, cache_dir=config.SER_MODEL_DIR
        )
        print("[OK] Speech Emotion Recognition model cached.\n")
    except Exception as e:
        print(f"[ERROR] Failed to download SER model: {e}")
        sys.exit(1)


def download_text_sentiment_model():
    """Pre-download the DistilBERT SST-2 sentiment classifier."""
    print(f"[DOWNLOAD] Text Sentiment model: {config.TEXT_SENTIMENT_MODEL_NAME}")

    os.environ["HF_HOME"] = config.TEXT_MODEL_DIR
    os.environ["TRANSFORMERS_CACHE"] = config.TEXT_MODEL_DIR

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    try:
        AutoTokenizer.from_pretrained(
            config.TEXT_SENTIMENT_MODEL_NAME, cache_dir=config.TEXT_MODEL_DIR
        )
        AutoModelForSequenceClassification.from_pretrained(
            config.TEXT_SENTIMENT_MODEL_NAME, cache_dir=config.TEXT_MODEL_DIR
        )
        print("[OK] Text Sentiment model cached.\n")
    except Exception as e:
        print(f"[ERROR] Failed to download text sentiment model: {e}")
        sys.exit(1)


def write_labels_file():
    """Write a unified labels.json used across the app for consistent mapping."""
    labels = {
        "fer_emotions": config.FER_EMOTION_LABELS,
        "unified_emotions": config.UNIFIED_EMOTIONS,
        "text_sentiment_labels": ["NEGATIVE", "POSITIVE"],
        "ser_dimensional_outputs": ["arousal", "dominance", "valence"],
        "ser_to_unified_mapping": {
            "high_arousal_positive_valence": "happy",
            "high_arousal_negative_valence": "angry",
            "low_arousal_negative_valence": "sad",
            "high_arousal_dominance_low_valence": "fear",
            "low_arousal_positive_valence": "neutral",
            "mid_arousal_negative_valence": "disgust",
            "sudden_high_arousal": "surprise",
        },
    }
    with open(config.LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"[OK] Wrote label mappings to {config.LABELS_PATH}\n")


def main():
    print("=" * 70)
    print(" MULTIMODAL SENTIMENT AI - MODEL DOWNLOAD & SETUP")
    print("=" * 70)
    print()

    download_fer_model()
    download_ser_model()
    download_text_sentiment_model()
    write_labels_file()

    print("=" * 70)
    print(" ALL MODELS DOWNLOADED SUCCESSFULLY")
    print(" You can now run: python app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
