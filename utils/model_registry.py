"""
utils/model_registry.py
=========================
Thread-safe, lazily-loaded singletons for the pretrained models.

The dashboard routes and the Unity REST API share the SAME model instances,
so each model is loaded at most once per process, even when several
requests arrive at the same time (Flask runs threaded).
"""

import logging
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_instances = {}


def _get_or_create(key, factory):
    inst = _instances.get(key)
    if inst is not None:
        return inst
    with _lock:
        inst = _instances.get(key)
        if inst is None:
            logger.info("Loading model '%s'...", key)
            inst = factory()
            _instances[key] = inst
            logger.info("Model '%s' loaded.", key)
    return inst


def get_face_detector():
    from utils.face_emotion import FaceEmotionDetector
    return _get_or_create("face", FaceEmotionDetector)


def get_ser_model():
    from utils.speech_emotion import SpeechEmotionRecognizer
    return _get_or_create("ser", SpeechEmotionRecognizer)


def get_text_model():
    from utils.text_sentiment import TextSentimentAnalyzer
    return _get_or_create("text", TextSentimentAnalyzer)


def is_loaded(key):
    return key in _instances


def set_instance(key, instance):
    """Register a pre-built instance (used by tests)."""
    with _lock:
        _instances[key] = instance


def clear():
    with _lock:
        _instances.clear()
