"""
Speech (Wav2Vec2) and text (DistilBERT) model loading + real-model tests.

* Loader / registry tests always run (tiny local checkpoints).
* Tests marked ``real_models`` use the REAL downloaded models and run only
  when `python download_models.py` has cached them (skipped otherwise).
"""

import glob
import os
import threading

import numpy as np
import pytest
import torch

import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEECH_SAMPLE = os.path.join(ROOT, "tests", "data", "librispeech_sample.flac")


def _cached(model_dir, repo):
    return bool(glob.glob(os.path.join(model_dir, f"models--{repo.replace('/', '--')}",
                                       "snapshots", "*", "model.safetensors")))


real_ser = pytest.mark.skipif(not _cached(config.SER_MODEL_DIR, config.SER_MODEL_NAME),
                              reason="Wav2Vec2 SER model not downloaded (run python download_models.py)")
real_text = pytest.mark.skipif(not _cached(config.TEXT_MODEL_DIR, config.TEXT_SENTIMENT_MODEL_NAME),
                               reason="DistilBERT model not downloaded (run python download_models.py)")


# ---------------------------------------------------------------------------
# Weight-norm loading (the audeering checkpoint uses weight_g / weight_v)
# ---------------------------------------------------------------------------
def test_old_weight_norm_checkpoint_loads_and_is_verified(tmp_path, tiny_ser_dir):
    """A checkpoint saved with the OLD weight-norm names (as the audeering
    model is) used to be rejected by the completeness check because
    transformers reports the new parametrization names as missing."""
    from safetensors.torch import load_file, save_file
    from utils.speech_emotion import load_emotion_model
    import shutil

    shutil.copytree(tiny_ser_dir, tmp_path, dirs_exist_ok=True)
    path = os.path.join(tmp_path, "model.safetensors")
    state = load_file(path)
    renamed = {}
    for k, v in state.items():
        k = k.replace("parametrizations.weight.original0", "weight_g")
        k = k.replace("parametrizations.weight.original1", "weight_v")
        renamed[k] = v
    assert any(k.endswith("weight_g") for k in renamed)
    save_file(renamed, path, metadata={"format": "pt"})

    model = load_emotion_model(str(tmp_path))
    conv = model.wav2vec2.encoder.pos_conv_embed.conv
    g = renamed["wav2vec2.encoder.pos_conv_embed.conv.weight_g"]
    v = renamed["wav2vec2.encoder.pos_conv_embed.conv.weight_v"]
    assert torch.equal(conv.parametrizations.weight.original0, g)
    assert torch.equal(conv.parametrizations.weight.original1, v)


def test_genuinely_missing_weights_are_still_rejected(tmp_path, tiny_ser_dir):
    from safetensors.torch import load_file, save_file
    from utils.speech_emotion import load_emotion_model
    import shutil

    shutil.copytree(tiny_ser_dir, tmp_path, dirs_exist_ok=True)
    path = os.path.join(tmp_path, "model.safetensors")
    state = {k: v for k, v in load_file(path).items() if not k.startswith("classifier.out_proj")}
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="randomly initialised"):
        load_emotion_model(str(tmp_path))


# ---------------------------------------------------------------------------
# Concurrent first-time model loading
# ---------------------------------------------------------------------------
def test_registry_serialises_concurrent_first_loads(monkeypatch):
    """Factories (which import transformers sub-modules) must never run
    concurrently; a parallel text+speech first load raised ImportError."""
    from utils import model_registry

    model_registry.clear()
    active = {"n": 0, "max": 0}
    lock = threading.Lock()

    def slow_factory(name):
        def build():
            with lock:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            threading.Event().wait(0.2)
            with lock:
                active["n"] -= 1
            return name
        return build

    monkeypatch.setattr(model_registry, "_build_ser", slow_factory("ser"))
    monkeypatch.setattr(model_registry, "_build_text", slow_factory("text"))
    results = {}
    threads = [threading.Thread(target=lambda f=f, k=k: results.__setitem__(k, f()))
               for k, f in (("ser", model_registry.get_ser_model), ("text", model_registry.get_text_model))
               for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert active["max"] == 1
    assert results == {"ser": "ser", "text": "text"}
    model_registry.clear()


# ---------------------------------------------------------------------------
# REAL DistilBERT
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_text_model():
    from utils.text_sentiment import TextSentimentAnalyzer
    return TextSentimentAnalyzer()


@real_text
@pytest.mark.parametrize("text,label", [
    ("I absolutely love this, it made my day!", "POSITIVE"),
    ("This is the worst experience I have ever had.", "NEGATIVE"),
    ("I'm not happy with how this turned out.", "NEGATIVE"),
    ("Honestly, it wasn't bad at all.", "POSITIVE"),
])
def test_real_distilbert_predictions(real_text_model, text, label):
    r = real_text_model.predict(text)
    assert r["sentiment"] == label
    assert r["confidence"] > 0.9
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["unified_emotion"] == ("happy" if label == "POSITIVE" else "sad")


@real_text
def test_real_distilbert_long_input_is_truncated_not_crashing(real_text_model):
    r = real_text_model.predict("great " * 2000)
    assert r["sentiment"] in ("POSITIVE", "NEGATIVE")


# ---------------------------------------------------------------------------
# REAL Wav2Vec2 speech emotion
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_ser_model():
    from utils.speech_emotion import SpeechEmotionRecognizer
    return SpeechEmotionRecognizer()


@real_ser
def test_real_ser_matches_published_reference_on_noise(real_ser_model):
    """audeering's README: 1 s of N(0,1) noise -> logits ~[0.672, 0.642, 0.499]
    (arousal, dominance, valence). A wrongly loaded model would not match."""
    outs = np.array([real_ser_model.predict_dimensions_batch(
        [np.random.RandomState(s).normal(size=16000)])[0] for s in range(3)])
    assert np.allclose(outs.mean(axis=0), [0.672, 0.642, 0.499], atol=0.03)


@real_ser
def test_real_ser_on_real_speech(real_ser_model):
    r = real_ser_model.predict(SPEECH_SAMPLE)
    assert r["emotion"] in config.UNIFIED_EMOTIONS
    assert r["probability_source"] == "dimensional_mapping"
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["confidence"] == max(r["probabilities"].values())
    dims = r["raw_dimensions"]
    assert set(dims) == {"arousal", "dominance", "valence"}
    assert all(0.0 <= v <= 1.0 for v in dims.values())
    # Calm, read audiobook speech: low-to-moderate arousal
    assert dims["arousal"] < 0.55
    assert r["duration_sec"] == pytest.approx(4.82, abs=0.05)


@real_ser
@real_text
def test_real_models_through_routes_and_fusion(tmp_path, no_network_transcription):
    """Real speech (browser-style webm) + real text through the Flask routes
    into the fusion engine, with the real models loaded via the registry."""
    import subprocess
    from app import create_app
    from utils import model_registry
    from utils.audio_utils import get_ffmpeg_exe
    from utils.session_store import SessionStore

    model_registry.clear()
    SessionStore().clear_all()
    webm = str(tmp_path / "recording.webm")
    subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", SPEECH_SAMPLE,
                    "-c:a", "libopus", webm], check=True)
    client = create_app().test_client()
    with open(webm, "rb") as f:
        r = client.post("/speech/analyze", data={"audio": (f, "recording.webm")},
                        content_type="multipart/form-data")
    assert r.status_code == 200
    emotion = r.get_json()["emotion"]
    assert emotion.get("error") is None, emotion
    assert emotion["emotion"] in config.UNIFIED_EMOTIONS and 0 < emotion["confidence"] <= 1

    r = client.post("/text/analyze", json={"text": "I'm really proud of what we built!"})
    assert r.status_code == 200 and r.get_json()["sentiment"] == "POSITIVE"

    fused = client.post("/fusion/run").get_json()
    assert sorted(fused["modalities_used"]) == ["text", "voice"]
    assert fused["modality_status"]["voice"]["status"] == "used"
    assert fused["modality_status"]["text"]["status"] == "used"
    assert abs(sum(fused["unified_probabilities"].values()) - 1) < 1e-2
    model_registry.clear()
    SessionStore().clear_all()
