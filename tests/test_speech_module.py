"""
Speech Emotion Recognition module: routes, STT decoupling, graph and
SHAP/LIME explanations.

Route-logic tests use the tiny Wav2Vec2-architecture checkpoint from
conftest; tests marked with ``real_ser`` use the REAL audeering model on real
LibriSpeech speech and are skipped if the model has not been downloaded.
"""

import os
import subprocess

import numpy as np
import pytest

import config
from tests.test_real_models import SPEECH_SAMPLE, real_ser
from utils.session_store import SessionStore


def _analyze(client, path, name="recording.wav"):
    with open(path, "rb") as f:
        return client.post("/speech/analyze", data={"audio": (f, name)},
                           content_type="multipart/form-data")


def _fake_stt(monkeypatch, text=None, error=None):
    calls = []

    def fake(wav_path):
        calls.append(wav_path)
        if error:
            return {"text": "", "success": False, "error": error}
        return {"text": text, "success": True, "error": None}
    import routes.speech_routes as sr
    monkeypatch.setattr(sr, "transcribe_audio", fake)
    return calls


# ---------------------------------------------------------------------------
# Speech-to-text can no longer replace / delay the emotion result
# ---------------------------------------------------------------------------
def test_analyze_returns_emotion_only_and_does_not_transcribe(client, media_dir, monkeypatch):
    calls = _fake_stt(monkeypatch, text="should not run")
    r = _analyze(client, media_dir / "speech.wav")
    body = r.get_json()
    assert r.status_code == 200
    assert body["emotion"]["emotion"] in config.UNIFIED_EMOTIONS
    assert 0 < body["emotion"]["confidence"] <= 1
    assert "transcription" not in body
    assert calls == []                       # STT is a separate request now
    voice = SessionStore().get_modality_result("voice")
    assert voice["recording_id"] == body["recording_id"]
    assert voice["source"] == "microphone"


def test_failed_transcription_never_touches_emotion(client, media_dir, monkeypatch):
    _fake_stt(monkeypatch, error="network down")
    body = _analyze(client, media_dir / "speech.wav").get_json()
    before = dict(SessionStore().get_modality_result("voice"))
    r = client.post("/speech/transcribe", json={"recording_id": body["recording_id"]})
    assert r.status_code == 200
    assert r.get_json()["transcription"]["success"] is False
    assert SessionStore().get_modality_result("voice") == before
    assert SessionStore().get_modality_result("transcription") is None


def test_transcript_always_belongs_to_the_stored_emotion(client, media_dir, monkeypatch):
    store = SessionStore()
    # Recording A: emotion + transcript stored together
    _fake_stt(monkeypatch, text="text of recording A")
    a = _analyze(client, media_dir / "speech.wav").get_json()["recording_id"]
    client.post("/speech/transcribe", json={"recording_id": a})
    assert store.get_modality_result("transcription") == "text of recording A"

    # Recording B: new emotion -> A's transcript must be cleared
    b = _analyze(client, media_dir / "speech.webm", "recording.webm").get_json()["recording_id"]
    assert store.get_modality_result("voice")["recording_id"] == b
    assert store.get_modality_result("transcription") is None
    _fake_stt(monkeypatch, text="text of recording B")
    assert client.post("/speech/transcribe", json={"recording_id": b}).get_json()["saved_with_emotion"]
    assert store.get_modality_result("transcription") == "text of recording B"

    # Recording C: emotion FAILS (too short) -> B's emotion stays, and C's
    # transcript must NOT be stored next to B's emotion.
    c_body = _analyze(client, media_dir / "short.wav").get_json()
    assert c_body["emotion"]["emotion"] is None and "short" in c_body["emotion"]["error"]
    _fake_stt(monkeypatch, text="text of recording C")
    r = client.post("/speech/transcribe", json={"recording_id": c_body["recording_id"]}).get_json()
    assert r["transcription"]["text"] == "text of recording C"   # still shown to the user
    assert r["saved_with_emotion"] is False
    assert store.get_modality_result("voice")["recording_id"] == b
    assert store.get_modality_result("transcription") == "text of recording B"


def test_transcribe_unknown_recording(client):
    assert client.post("/speech/transcribe", json={"recording_id": "nope"}).status_code == 404
    assert client.post("/speech/transcribe", json={}).status_code == 404


def test_speech_to_text_has_network_timeout():
    import utils.speech_to_text as stt
    assert stt._recognizer.operation_timeout == 15


def test_bad_audio_is_rejected_cleanly(client, tmp_path):
    bad = tmp_path / "x.wav"
    bad.write_bytes(b"not audio at all")
    r = _analyze(client, bad)
    assert r.status_code == 400 and "decode" in r.get_json()["error"]
    with open(bad, "rb") as f:
        r = client.post("/speech/analyze", data={"audio": (f, "x.exe")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_model_status_and_warmup(client):
    s = client.get("/speech/model-status").get_json()
    assert s["loaded"] is True and s["model"] == config.SER_MODEL_NAME  # tiny model registered
    assert client.post("/speech/warmup").get_json()["loaded"] is True


def test_video_transcript_not_stored_without_its_emotion(client, media_dir, monkeypatch):
    """Upload Video: if the clip's speech emotion fails, its transcript must
    not be stored next to an older recording's emotion."""
    import routes.video_routes as vr
    store = SessionStore()
    _fake_stt(monkeypatch, text="mic text")
    rec = _analyze(client, media_dir / "speech.wav").get_json()["recording_id"]
    client.post("/speech/transcribe", json={"recording_id": rec})

    monkeypatch.setattr(vr, "transcribe_audio", lambda p: {"text": "video text", "success": True, "error": None})

    class Broken:
        def predict(self, path):
            raise RuntimeError("model error")
    monkeypatch.setattr(vr.model_registry, "get_ser_model", lambda: Broken())
    if not os.path.exists(config.FER_MODEL_PATH):
        pytest.skip("FER model needed for the video pipeline")
    vr._jobs["j"] = {"status": "processing", "progress": 0}
    vr.process_video_job("j", str(media_dir / "with_audio.mp4"))
    assert vr._jobs["j"]["status"] == "completed"
    assert "transcription" not in vr._jobs["j"]["summary"]["saved_for_fusion"]
    assert store.get_modality_result("voice")["recording_id"] == rec
    assert store.get_modality_result("transcription") == "mic text"


# ---------------------------------------------------------------------------
# Frontend wiring
# ---------------------------------------------------------------------------
def test_speech_page_has_chart_and_separate_transcription_ui(client):
    page = client.get("/speech/").data.decode()
    assert 'id="speechProbChart"' in page and 'class="chart-box' in page
    assert "js/charts.js" in page and "js/speech.js" in page
    assert 'id="serModelStatus"' in page and 'id="transcriptionSpinner"' in page
    js = open(os.path.join(config.BASE_DIR, "static", "js", "speech.js")).read()
    assert "/speech/transcribe" in js and "/speech/warmup" in js
    assert "buildProbabilityBarsHTML" not in js


# ---------------------------------------------------------------------------
# REAL Wav2Vec2 model on real speech
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_ser_instance():
    from utils.speech_emotion import SpeechEmotionRecognizer
    return SpeechEmotionRecognizer()


@pytest.fixture()
def real_client(app, real_ser_instance):
    from utils import model_registry
    model_registry.set_instance("ser", real_ser_instance)
    return app.test_client()


@real_ser
def test_real_model_browser_webm_through_route(real_client, tmp_path, monkeypatch):
    from utils.audio_utils import get_ffmpeg_exe
    _fake_stt(monkeypatch, text="nor is mister quilter's manner less interesting than his matter")
    webm = tmp_path / "recording.webm"
    subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", SPEECH_SAMPLE,
                    "-c:a", "libopus", str(webm)], check=True)
    body = _analyze(real_client, webm, "recording.webm").get_json()
    emo = body["emotion"]
    assert emo.get("error") is None, emo
    assert emo["emotion"] in config.UNIFIED_EMOTIONS
    assert emo["confidence"] == max(emo["probabilities"].values())
    assert abs(sum(emo["probabilities"].values()) - 1) < 1e-3
    assert emo["inference_ms"] > 0 and emo["duration_sec"] == pytest.approx(4.82, abs=0.1)
    assert all(0 <= v <= 1 for v in emo["raw_dimensions"].values())
    tr = real_client.post("/speech/transcribe", json={"recording_id": body["recording_id"]}).get_json()
    assert tr["saved_with_emotion"] is True
    # Fusion uses the stored real speech emotion
    fused = real_client.post("/fusion/run").get_json()
    assert fused["modality_status"]["voice"]["status"] == "used"


@real_ser
def test_real_model_speech_shap_and_lime_explanations(real_client, tmp_path, monkeypatch):
    import soundfile as sf
    _fake_stt(monkeypatch, text="x")
    wav = tmp_path / "sample.wav"
    data, sr = sf.read(SPEECH_SAMPLE)
    sf.write(str(wav), data, sr)
    body = _analyze(real_client, wav, "sample.wav").get_json()
    stored = body["emotion"]
    for url in ("/explain/speech/shap", "/explain/speech/lime"):
        r = real_client.post(url).get_json()
        assert r["success"], r
        assert r["recording_id"] == body["recording_id"]
        assert r["matches_analysis"] is True
        assert r["predicted_emotion"] == stored["emotion"]
        assert r["confidence"] == pytest.approx(stored["confidence"], abs=1e-3)
        assert 5 <= len(r["segments"]) <= 10
        assert r["plot_base64"].startswith("data:image/png;base64,")
        if "shap_values" in r:
            # SHAP efficiency on the REAL model: baseline + contributions = output
            assert r["base_value"] + sum(r["shap_values"]) == pytest.approx(r["confidence"], abs=2e-3)
            assert r["base_value_label"].startswith("SHAP baseline")
        else:
            assert 0 <= r["local_fit_r2"] <= 1
            assert any(abs(w) > 1e-4 for w in r["lime_weights"])
