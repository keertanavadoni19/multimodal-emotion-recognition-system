"""Phase 1: dependency pin, static files, debug mode, webcam init, SER model loading."""

import importlib
import os
import re

import numpy as np
import pytest

import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- MediaPipe
def test_mediapipe_pin_has_solutions_api():
    req = open(os.path.join(ROOT, "requirements.txt")).read()
    assert re.search(r"^mediapipe==0\.10\.21$", req, re.M), "mediapipe must be pinned to 0.10.21"
    assert not re.search(r"^PyAudio", req, re.M | re.I), "PyAudio is unused and should not be required"
    import mediapipe as mp
    assert hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
    from utils.behavior_analysis import MEDIAPIPE_ERROR
    assert MEDIAPIPE_ERROR is None


# ------------------------------------------------------------ behavior.js
def test_behavior_script_filename_matches_template(client):
    template = open(os.path.join(ROOT, "templates", "behavior.html")).read()
    assert "js/behavior.js" in template
    assert os.path.exists(os.path.join(ROOT, "static", "js", "behavior.js"))
    assert not os.path.exists(os.path.join(ROOT, "static", "js", "behaviour.js"))
    page = client.get("/behavior/")
    assert page.status_code == 200
    assert b"js/behavior.js" in page.data
    assert client.get("/static/js/behavior.js").status_code == 200


# ---------------------------------------------------------------- debug mode
def test_debug_disabled_by_default(monkeypatch):
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    cfg = importlib.reload(config)
    try:
        assert cfg.DEBUG_MODE is False
        assert cfg.Config.DEBUG is False
        monkeypatch.setenv("FLASK_DEBUG", "1")
        assert importlib.reload(config).DEBUG_MODE is True
    finally:
        monkeypatch.delenv("FLASK_DEBUG", raising=False)
        importlib.reload(config)


def test_app_not_in_debug(app):
    assert app.debug is False


# ------------------------------------------------------------------ webcam
@pytest.mark.parametrize("system,first", [("Windows", "DSHOW"), ("Darwin", "AVFOUNDATION"), ("Linux", "V4L2")])
def test_camera_backend_order_per_platform(monkeypatch, system, first):
    from utils import camera
    monkeypatch.setattr(camera.platform, "system", lambda: system)
    monkeypatch.setattr(config, "CAMERA_BACKENDS", "")
    names = [n for n, _ in camera._backend_candidates()]
    assert names[0] == first
    assert names[-1] == "ANY"


def test_camera_backend_override(monkeypatch):
    from utils import camera
    monkeypatch.setattr(config, "CAMERA_BACKENDS", "V4L2, NOT_A_BACKEND")
    names = [n for n, _ in camera._backend_candidates()]
    assert names == ["V4L2", "ANY"]


def test_camera_open_real_device_or_graceful_failure():
    """Opens the real webcam if this machine has one; otherwise must fail cleanly."""
    from utils import camera
    cap = camera.open_camera()
    try:
        status = camera.camera_status()
        if cap is None:
            assert status["open"] is False
            assert "Could not open webcam" in status["error"]
            ok, frame = camera.read_frame()
            assert ok is False and frame is None
        else:
            ok, frame = camera.read_frame()
            assert ok and frame is not None and frame.ndim == 3
    finally:
        camera.release_camera()
    assert camera.camera_status()["open"] is False


def test_stream_endpoints_return_503_without_camera(client, monkeypatch):
    from utils import camera
    monkeypatch.setattr(camera, "open_camera", lambda index=None: None)
    for url in ("/webcam/stream", "/behavior/stream"):
        r = client.get(url)
        assert r.status_code == 503
        assert "error" in r.get_json()


# ---------------------------------------------------------- SER model loading
def test_old_sequence_classification_class_randomly_initialises_head(tiny_ser_dir):
    """Documents the original bug: this checkpoint's head is NOT loadable by
    Wav2Vec2ForSequenceClassification (its weights are dropped)."""
    from transformers import Wav2Vec2ForSequenceClassification
    _, info = Wav2Vec2ForSequenceClassification.from_pretrained(tiny_ser_dir, output_loading_info=True)
    assert "classifier.weight" in info["missing_keys"]
    assert "classifier.dense.weight" in info["unexpected_keys"]


def test_emotion_model_loads_every_head_weight(tiny_ser_dir):
    from utils.speech_emotion import EmotionModel
    _, info = EmotionModel.from_pretrained(tiny_ser_dir, output_loading_info=True)
    assert info["missing_keys"] == []
    assert info["unexpected_keys"] == []


def test_loader_refuses_checkpoint_without_regression_head(tmp_path, tiny_ser_dir):
    """A checkpoint with a different head must raise, never run with random weights."""
    from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification
    from utils.speech_emotion import load_emotion_model
    cfg = Wav2Vec2Config.from_pretrained(tiny_ser_dir)
    Wav2Vec2ForSequenceClassification(cfg).save_pretrained(tmp_path)
    with pytest.raises(RuntimeError, match="randomly initialised"):
        load_emotion_model(str(tmp_path))


def test_ser_inference_pipeline(tiny_ser, media_dir):
    out = tiny_ser.predict(str(media_dir / "speech.wav"))
    assert set(out["raw_dimensions"]) == {"arousal", "dominance", "valence"}
    assert out["probability_source"] == "dimensional_mapping"
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-3
    assert out["emotion"] == max(out["probabilities"], key=out["probabilities"].get)
    assert out["duration_sec"] == pytest.approx(2.0, abs=0.01)


def test_ser_rejects_short_and_silent_audio(tiny_ser, media_dir):
    with pytest.raises(ValueError, match="too short"):
        tiny_ser.predict(str(media_dir / "short.wav"))
    with pytest.raises(ValueError, match="silent"):
        tiny_ser.predict(str(media_dir / "silent.wav"))


def test_regression_head_matches_published_forward():
    """Mean-pool -> dropout -> dense -> tanh -> dropout -> out_proj (eval mode)."""
    import torch
    from transformers import Wav2Vec2Config
    from utils.speech_emotion import RegressionHead
    cfg = Wav2Vec2Config(hidden_size=8, num_labels=3, final_dropout=0.1)
    head = RegressionHead(cfg).eval()
    x = torch.randn(2, 8)
    expected = head.out_proj(torch.tanh(head.dense(x)))
    assert torch.allclose(head(x), expected)


def test_dimension_mapping_behaviour():
    from utils.speech_emotion import dimensions_to_distribution
    dist, top = dimensions_to_distribution(0.5, 0.5, 0.5)
    assert top == "neutral"
    assert abs(sum(dist.values()) - 1) < 1e-3
    _, top = dimensions_to_distribution(0.8, 0.7, 0.9)   # aroused, dominant, positive
    assert top == "happy"
    _, top = dimensions_to_distribution(0.35, 0.35, 0.2)  # calm, submissive, negative
    assert top == "sad"
    _, top = dimensions_to_distribution(0.8, 0.65, 0.25)  # aroused, dominant, negative
    assert top == "angry"
