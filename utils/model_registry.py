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

# RLock: model construction may import modules that themselves use the registry.
_lock = threading.RLock()
_instances = {}


def _get_or_create(key, factory):
    """
    Return the cached instance or build it with ``factory()``.

    The factory runs INSIDE the lock and is responsible for importing its
    module. Importing transformers sub-modules from two threads at once is
    not safe: a request for the text model arriving while the speech model
    was loading failed with "ImportError: cannot import name 'AutoTokenizer'
    from 'transformers'" (reproduced 5/5 with concurrent first loads).
    Doing the import under the same lock serialises all first-time loads.
    """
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


def _build_face():
    from utils.face_emotion import FaceEmotionDetector
    return FaceEmotionDetector()


def _build_ser():
    from utils.speech_emotion import SpeechEmotionRecognizer
    return SpeechEmotionRecognizer()


def _build_text():
    from utils.text_sentiment import TextSentimentAnalyzer
    return TextSentimentAnalyzer()


def get_face_detector():
    return _get_or_create("face", _build_face)


def get_ser_model():
    return _get_or_create("ser", _build_ser)


def get_text_model():
    return _get_or_create("text", _build_text)


def is_loaded(key):
    return key in _instances


def set_instance(key, instance):
    """Register a pre-built instance (used by tests)."""
    with _lock:
        _instances[key] = instance


def clear():
    with _lock:
        _instances.clear()
