"""
SHAP / LIME explainability tests.

* Face explanations use the REAL mini_XCEPTION model on a real smiling face.
* Text/speech explanations run on the tiny stand-in checkpoints (structure)
  and on small deterministic models with KNOWN behaviour, to check that the
  explainers attribute importance to the right features. Those deterministic
  models exist only in these tests; the app always explains the real models.
"""

import os

import numpy as np
import pytest

import config
from tests.conftest import fer_available
from utils import explainability as X
from utils import model_registry


# ---------------------------------------------------------------------------
# Deterministic models with known behaviour
# ---------------------------------------------------------------------------
class KeywordSentimentModel:
    """P(POSITIVE) rises with 'great' and falls with 'terrible'."""
    id2label = {0: "NEGATIVE", 1: "POSITIVE"}

    def predict_proba_batch(self, texts):
        out = []
        for t in texts:
            words = t.lower().split()
            z = 2.0 * sum(w.strip(".,!?") == "great" for w in words) \
                - 2.0 * sum(w.strip(".,!?") == "terrible" for w in words)
            p = 1 / (1 + np.exp(-z))
            out.append([1 - p, p])
        return np.array(out)


class EnergySER:
    """Arousal/valence driven only by the energy of the clip's SECOND half."""
    target_sr = 16000

    def predict_dimensions_batch(self, signals):
        rows = []
        for s in signals:
            e = float(np.mean(np.asarray(s[len(s) // 2:]) ** 2)) * 20
            rows.append([min(1.0, 0.3 + e), 0.5, min(1.0, 0.3 + e)])
        return np.array(rows)


@pytest.fixture()
def keyword_model():
    model_registry.set_instance("text", KeywordSentimentModel())
    yield
    model_registry.clear()


# ---------------------------------------------------------------------------
# Root-cause regression: SHAP + transformers + Keras 3
# ---------------------------------------------------------------------------
def test_use_tf_disabled_so_shap_can_probe_models():
    assert os.environ.get("USE_TF") == "0"
    import shap
    # This constructor probes transformers.TFPreTrainedModel; it raised with
    # TensorFlow 2.16 / Keras 3 before USE_TF=0 was set.
    shap.Explainer(lambda x: np.zeros((len(x), 2)), shap.maskers.Text(tokenizer=r"\W+"),
                   algorithm="permutation")


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def test_text_shap_attributes_the_right_word_and_is_additive(keyword_model):
    r = X.explain_text_sentiment_shap("what a great day")
    assert r["success"], r
    assert r["predicted_label"] == "POSITIVE"
    contrib = dict(zip(r["words"], r["shap_values"]))
    assert max(contrib, key=contrib.get) == "great"
    assert all(abs(contrib[w]) < 1e-6 for w in ("what", "a", "day"))
    # SHAP efficiency: base value + sum of contributions == model output
    assert r["base_value"] + sum(r["shap_values"]) == pytest.approx(r["probability"], abs=1e-3)
    assert r["plot_base64"].startswith("data:image/png;base64,")


def test_text_shap_single_word_is_exact(keyword_model):
    r = X.explain_text_sentiment_shap("terrible")
    assert r["success"], r
    assert r["predicted_label"] == "NEGATIVE"
    assert r["words"] == ["terrible"]
    assert r["base_value"] + r["shap_values"][0] == pytest.approx(r["probability"], abs=1e-3)
    assert r["shap_values"][0] > 0.3  # 'terrible' pushes towards NEGATIVE


def test_text_shap_long_punctuated_text(keyword_model):
    text = ("well, it's... honestly great!! " * 60).strip()  # ~300 regex tokens
    r = X.explain_text_sentiment_shap(text)
    assert r["success"], r
    assert len(r["words"]) > 200


def test_text_lime_attributes_the_right_word(keyword_model):
    r = X.explain_text_sentiment_lime("the food was terrible today")
    assert r["success"], r
    assert r["predicted_label"] == "NEGATIVE"
    assert r["top_features"][0]["feature"] == "terrible"
    assert r["top_features"][0]["value"] > 0
    assert 0.0 <= r["local_fit_r2"] <= 1.0


@pytest.mark.parametrize("fn", [X.explain_text_sentiment_shap, X.explain_text_sentiment_lime])
def test_text_explainers_reject_empty_text(keyword_model, fn):
    r = fn("   ")
    assert r["success"] is False and r["message"]


def test_text_explainers_run_on_real_distilbert_architecture(tiny_text):
    """Real TextSentimentAnalyzer code path (tiny DistilBERT checkpoint)."""
    model_registry.set_instance("text", tiny_text)
    try:
        for fn in (X.explain_text_sentiment_shap, X.explain_text_sentiment_lime):
            r = fn("i love this great day")
            assert r["success"], r
            assert r["predicted_label"] in ("POSITIVE", "NEGATIVE")
            assert r["plot_base64"]
        assert X.explain_text_sentiment_shap("great")["success"]  # one word
    finally:
        model_registry.clear()


# ---------------------------------------------------------------------------
# Face (real FER model)
# ---------------------------------------------------------------------------
@fer_available
def test_batched_face_prediction_matches_single(real_face_detector, face_image):
    real_face_detector.predict(face_image, cache=True)
    crop = real_face_detector.last_face_crop
    single = real_face_detector.predict_from_face_crop(crop)
    batch = real_face_detector.predict_batch_from_face_crops(np.stack([crop, crop]))
    assert batch.shape == (2, 7)
    assert np.allclose(batch[0], single, atol=1e-5)
    with pytest.raises(ValueError):
        real_face_detector.predict_batch_from_face_crops(np.zeros((1, 32, 32)))


@fer_available
def test_face_shap_on_real_model(real_face_detector, face_image):
    real_face_detector.predict(face_image, cache=True)
    r = X.explain_face_emotion_shap(real_face_detector.last_face_crop, real_face_detector)
    assert r["success"], r
    assert r["predicted_emotion"] == "happy"
    assert r["base_value"] + r["shap_sum"] == pytest.approx(r["confidence"], abs=0.02)
    # The smile (lower part of the face) is the main evidence for "happy"
    assert r["top_features"][0]["feature"].startswith("lower")
    assert r["top_features"][0]["value"] > 0


@fer_available
def test_face_lime_on_real_model(real_face_detector, face_image):
    real_face_detector.predict(face_image, cache=True)
    r = X.explain_face_emotion_lime(real_face_detector.last_face_crop, real_face_detector)
    assert r["success"], r
    assert r["predicted_emotion"] == "happy"
    assert r["num_superpixels"] >= 20  # default quickshift gave only ~3
    assert "lower" in r["top_features"][0]["feature"]
    assert r["top_features"][0]["value"] > 0


@fer_available
@pytest.mark.parametrize("fn", [X.explain_face_emotion_shap, X.explain_face_emotion_lime])
def test_face_explainers_validate_input(real_face_detector, fn):
    assert fn(None, real_face_detector)["success"] is False
    bad = fn(np.zeros((32, 32), np.uint8), real_face_detector)
    assert bad["success"] is False and "shape" in bad["message"]


# ---------------------------------------------------------------------------
# Speech
# ---------------------------------------------------------------------------
@pytest.fixture()
def second_half_loud_wav(tmp_path):
    import soundfile as sf
    sr = 16000
    t = np.arange(2 * sr) / sr
    sig = 0.01 * np.sin(2 * np.pi * 200 * t)
    sig[sr:] = 0.4 * np.sin(2 * np.pi * 200 * t[sr:])
    path = tmp_path / "loud_end.wav"
    sf.write(str(path), sig.astype(np.float32), sr)
    return str(path)


def test_speech_shap_attributes_the_loud_segments(second_half_loud_wav):
    r = X.explain_speech_emotion_shap(second_half_loud_wav, EnergySER())
    assert r["success"], r
    n = len(r["segments"])
    values = np.array(r["shap_values"])
    assert np.all(np.abs(values[: n // 2]) < 1e-9)          # first half is irrelevant
    assert np.abs(values[n // 2:]).sum() > 0                  # second half drives it
    assert r["base_value"] + values.sum() == pytest.approx(r["confidence"], abs=1e-3)


def test_speech_lime_attributes_the_loud_segments(second_half_loud_wav):
    r = X.explain_speech_emotion_lime(second_half_loud_wav, EnergySER())
    assert r["success"], r
    n = len(r["segments"])
    weights = np.abs(np.array(r["lime_weights"]))
    # LIME is a sampled estimate, so irrelevant segments get small non-zero
    # weights; the loud half must still clearly dominate.
    assert int(np.argmax(weights)) >= n // 2
    assert weights[n // 2:].sum() > 3 * weights[: n // 2].sum()


def test_speech_explainers_on_real_wav2vec2_architecture(tiny_ser, media_dir):
    for fn in (X.explain_speech_emotion_shap, X.explain_speech_emotion_lime):
        r = fn(str(media_dir / "speech.wav"), tiny_ser)
        assert r["success"], r
        assert r["predicted_emotion"] in config.UNIFIED_EMOTIONS
        assert 2 <= len(r["segments"]) <= X.SPEECH_MAX_SEGMENTS
        assert r["plot_base64"]


def test_speech_explainers_handle_bad_input(tiny_ser, media_dir):
    for fn in (X.explain_speech_emotion_shap, X.explain_speech_emotion_lime):
        assert fn(None, tiny_ser)["success"] is False
        assert fn(str(media_dir / "nope.wav"), tiny_ser)["success"] is False
        short = fn(str(media_dir / "short.wav"), tiny_ser)
        assert short["success"] is False and "short" in short["message"]


def test_speech_batch_prediction_matches_single(tiny_ser, media_dir):
    import librosa
    sig, _ = librosa.load(str(media_dir / "speech.wav"), sr=16000)
    single = tiny_ser.predict_dimensions(sig)
    batch = tiny_ser.predict_dimensions_batch([sig, sig])
    expected = [single[k] for k in ("arousal", "dominance", "valence")]
    assert np.allclose(batch[0], expected, atol=1e-4)
    assert np.allclose(batch[1], expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def test_explain_routes_preconditions(client):
    avail = client.get("/explain/available").get_json()
    assert set(avail) == {"text_shap", "text_lime", "face_shap", "face_lime", "speech_shap", "speech_lime"}
    assert not any(avail.values())
    for url in ("/explain/text/shap", "/explain/text/lime", "/explain/speech/shap", "/explain/speech/lime"):
        r = client.post(url)
        assert r.status_code == 400 and "error" in r.get_json()


def test_explain_routes_text_and_speech_end_to_end(client, media_dir, no_network_transcription):
    assert client.post("/text/analyze", json={"text": "i love this great day"}).status_code == 200
    with open(media_dir / "speech.wav", "rb") as f:
        assert client.post("/speech/analyze", data={"audio": (f, "a.wav")},
                           content_type="multipart/form-data").status_code == 200
    avail = client.get("/explain/available").get_json()
    assert avail["text_shap"] and avail["speech_shap"]
    for url, key in (("/explain/text/shap", "shap_text"), ("/explain/text/lime", "lime_text"),
                     ("/explain/speech/shap", "shap_speech"), ("/explain/speech/lime", "lime_speech")):
        r = client.post(url)
        body = r.get_json()
        assert r.status_code == 200 and body["success"], (url, body)
        assert client.get("/results/full").status_code == 200
    from utils.session_store import SessionStore
    assert SessionStore().get_modality_result("shap_speech")["modality"] == "speech"
    assert client.get("/report/download").data[:4] == b"%PDF"


@fer_available
def test_explain_face_routes_with_capture(client, face_image):
    from utils.session_store import SessionStore
    model_registry.get_face_detector().last_face_crop = None
    assert client.post("/explain/face/lime").status_code == 400
    model_registry.get_face_detector().predict(face_image, cache=True)
    assert client.get("/explain/available").get_json()["face_lime"] is True
    for url in ("/explain/face/shap", "/explain/face/lime"):
        body = client.post(url).get_json()
        assert body["success"] and body["predicted_emotion"] == "happy", body
    assert SessionStore().get_modality_result("lime_face")["num_superpixels"] >= 20


def test_explain_route_reports_unavailable_model(client, monkeypatch):
    from utils.session_store import SessionStore
    SessionStore().set_modality_result("text", {"text": "hello"})

    def boom():
        raise RuntimeError("weights missing")
    monkeypatch.setattr(model_registry, "get_text_model", boom)
    r = client.post("/explain/text/shap")
    assert r.status_code == 503 and "weights missing" in r.get_json()["error"]


def test_explain_page_renders_all_cards(client):
    page = client.get("/explain/").data.decode()
    for prefix in ("shapText", "limeText", "shapFace", "limeFace", "shapSpeech", "limeSpeech"):
        for suffix in ("Btn", "Badge", "Spinner", "Error", "Result", "Img", "Summary", "Features"):
            assert f'id="{prefix}{suffix}"' in page
