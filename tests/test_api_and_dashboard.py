"""Phase 4/5: Unity REST API + existing dashboard / results / PDF report."""

import base64
import io

import pytest

import config
from tests.conftest import fer_available

API = "/api/v1"


def _err(r):
    body = r.get_json()
    assert body["success"] is False
    return body["error"]["code"]


# ------------------------------------------------------------------ health
def test_health(client):
    r = client.get(f"{API}/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] and body["api_version"] == "1.0"
    assert body["models"]["behavior"]["available"] is True


def test_unknown_endpoint_and_wrong_method_are_json(client):
    assert client.get(f"{API}/nope").status_code == 404
    assert _err(client.get(f"{API}/nope")) == "not_found"
    r = client.get(f"{API}/text")
    assert r.status_code == 405 and _err(r) == "method_not_allowed"


# -------------------------------------------------------------------- face
@fer_available
def test_face_multipart(client, face_jpeg):
    r = client.post(f"{API}/face", data={"frame": (io.BytesIO(face_jpeg), "f.jpg")},
                    headers={"X-Session-Id": "unity-1"}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["session_id"] == "unity-1"
    assert body["face"]["face_detected"] is True
    assert body["face"]["emotion"] == "happy"
    assert len(body["face"]["bbox"]) == 4
    assert body["session_face_summary"]["source"] == "unity"


@fer_available
def test_face_base64_with_behavior(client, face_jpeg):
    payload = {"image_base64": base64.b64encode(face_jpeg).decode(), "session_id": "b64", "behavior": True}
    r = client.post(f"{API}/face", json=payload)
    assert r.status_code == 200, r.get_json()
    beh = r.get_json()["behavior"]
    assert beh["available"] is True
    assert beh["frame"]["face_detected"] is True and beh["frame"]["is_smiling"] is True
    assert beh["summary"]["status"] == "insufficient_data"  # one frame is not enough


@fer_available
def test_face_raw_body(client, face_jpeg):
    r = client.post(f"{API}/face", data=face_jpeg, content_type="image/jpeg")
    assert r.status_code == 200
    assert r.get_json()["session_id"] == "default"


@fer_available
def test_face_without_a_face(client):
    import cv2
    import numpy as np
    ok, buf = cv2.imencode(".png", np.full((240, 320, 3), 127, np.uint8))
    r = client.post(f"{API}/face", data=buf.tobytes(), content_type="image/png",
                    headers={"X-Session-Id": "noface"})
    assert r.status_code == 200
    assert r.get_json()["face"]["face_detected"] is False
    assert r.get_json()["session_face_summary"] is None
    assert client.post(f"{API}/fusion", json={"session_id": "noface"}).status_code == 404


def test_face_validation_errors(client):
    r = client.post(f"{API}/face", json={})
    assert r.status_code == 400 and _err(r) == "missing_input"
    r = client.post(f"{API}/face", json={"image_base64": "!!!notbase64"})
    assert r.status_code == 400 and _err(r) == "invalid_base64"
    r = client.post(f"{API}/face", json={"image_base64": base64.b64encode(b"not an image").decode()})
    assert r.status_code == 400 and _err(r) == "invalid_image"
    r = client.post(f"{API}/face", data=b"x", content_type="image/png", headers={"X-Session-Id": "bad id!"})
    assert r.status_code == 400 and _err(r) == "invalid_session_id"
    r = client.post(f"{API}/face", data="{bad", content_type="application/json")
    assert r.status_code == 400 and _err(r) == "invalid_json"


def test_face_payload_too_large(client, monkeypatch):
    monkeypatch.setattr(config, "API_MAX_IMAGE_BYTES", 10)
    r = client.post(f"{API}/face", data=b"0" * 100, content_type="image/jpeg")
    assert r.status_code == 413 and _err(r) == "payload_too_large"


def test_api_never_opens_server_camera(client, monkeypatch, face_jpeg):
    from utils import camera
    monkeypatch.setattr(camera, "open_camera", lambda *a, **k: pytest.fail("API opened the webcam"))
    client.post(f"{API}/face", data=face_jpeg, content_type="image/jpeg")


# ------------------------------------------------------------------ speech
def test_speech_wav_multipart(client, media_dir, no_network_transcription):
    with open(media_dir / "speech.wav", "rb") as f:
        r = client.post(f"{API}/speech", data={"audio": (f, "clip.wav"), "session_id": "s1"},
                        content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["emotion"]["emotion"] in config.UNIFIED_EMOTIONS
    assert set(body["emotion"]["raw_dimensions"]) == {"arousal", "dominance", "valence"}
    assert body["transcription"]["text"] == "hello from the test"


def test_speech_webm_base64_without_transcription(client, media_dir, no_network_transcription):
    data = base64.b64encode((media_dir / "speech.webm").read_bytes()).decode()
    r = client.post(f"{API}/speech", json={"audio_base64": data, "transcribe": False, "session_id": "s2"})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["transcription"] is None
    assert no_network_transcription == []


def test_speech_errors(client, media_dir):
    r = client.post(f"{API}/speech", data={"audio": (io.BytesIO(b"garbage"), "a.wav")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and _err(r) == "invalid_audio"
    r = client.post(f"{API}/speech", data={"audio": (io.BytesIO(b"x"), "a.exe")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and _err(r) == "unsupported_format"
    with open(media_dir / "short.wav", "rb") as f:
        r = client.post(f"{API}/speech", data={"audio": (f, "s.wav")}, content_type="multipart/form-data")
    assert r.status_code == 422 and _err(r) == "unusable_audio"


# -------------------------------------------------------------------- text
def test_text(client):
    r = client.post(f"{API}/text", json={"text": "i love this", "session_id": "t1"})
    assert r.status_code == 200, r.get_json()
    res = r.get_json()["result"]
    assert res["sentiment"] in ("POSITIVE", "NEGATIVE")
    assert abs(sum(res["probabilities"].values()) - 1) < 1e-3


def test_text_validation(client, monkeypatch):
    assert _err(client.post(f"{API}/text", json={"text": "   "})) == "missing_input"
    assert _err(client.post(f"{API}/text", json={"text": 5})) == "missing_input"
    assert _err(client.post(f"{API}/text", data="hi", content_type="text/plain")) == "invalid_json"
    monkeypatch.setattr(config, "API_MAX_TEXT_CHARS", 5)
    assert _err(client.post(f"{API}/text", json={"text": "too long text"})) == "text_too_long"


# ------------------------------------------------------------------ fusion
def test_fusion_requires_session_data(client):
    r = client.post(f"{API}/fusion", json={"session_id": "empty"})
    assert r.status_code == 404 and _err(r) == "no_session_data"


@fer_available
def test_fusion_combines_session_modalities_and_isolates_sessions(client, face_jpeg, media_dir,
                                                                  no_network_transcription):
    h = {"X-Session-Id": "unity-fuse"}
    assert client.post(f"{API}/face", data=face_jpeg, content_type="image/jpeg", headers=h).status_code == 200
    assert client.post(f"{API}/text", json={"text": "great day"}, headers=h).status_code == 200
    with open(media_dir / "speech.wav", "rb") as f:
        assert client.post(f"{API}/speech", data={"audio": (f, "a.wav")}, headers=h,
                           content_type="multipart/form-data").status_code == 200
    r = client.post(f"{API}/fusion", json={}, headers=h)
    assert r.status_code == 200, r.get_json()
    fusion = r.get_json()["fusion"]
    assert sorted(fusion["modalities_used"]) == ["face", "text", "voice"]
    assert fusion["modality_status"]["behavior"]["status"] == "missing"
    assert abs(sum(fusion["unified_probabilities"].values()) - 1) < 1e-2

    # max_age_sec=0 disables expiry; a tiny max age makes everything stale
    import time
    time.sleep(0.05)
    r = client.post(f"{API}/fusion", json={"max_age_sec": 0.01}, headers=h)
    assert r.status_code == 422 and _err(r) == "no_usable_modalities"
    assert _err(client.post(f"{API}/fusion", json={"max_age_sec": "x"}, headers=h)) == "invalid_input"

    # Unity data must not leak into the dashboard session or other clients
    assert client.get("/results/full").get_json()["has_any_data"] is False
    assert client.post(f"{API}/fusion", json={"session_id": "other"}).status_code == 404

    info = client.get(f"{API}/session", headers=h).get_json()
    assert set(info["modalities"]) >= {"face", "text", "voice", "fusion"}
    assert client.delete(f"{API}/session", headers=h).get_json()["deleted"] is True
    assert client.get(f"{API}/session", headers=h).get_json()["exists"] is False


# --------------------------------------------------------------- API key
def test_api_key_enforced_when_configured(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    r = client.get(f"{API}/health")
    assert r.status_code == 401 and _err(r) == "unauthorized"
    assert client.get(f"{API}/health", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(f"{API}/health", headers={"X-API-Key": "secret"}).status_code == 200


# ------------------------------------------------------- dashboard pages
@pytest.mark.parametrize("path", ["/", "/webcam/", "/video/", "/speech/", "/text/", "/behavior/",
                                  "/fusion/", "/explain/", "/results/", "/health"])
def test_dashboard_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_upload_page_loads_its_script(client):
    page = client.get("/video/").data
    assert b"js/upload.js" in page and b"audioCard" in page


def test_dashboard_speech_and_text_flow_to_results_and_report(client, media_dir, no_network_transcription):
    with open(media_dir / "speech.webm", "rb") as f:
        r = client.post("/speech/analyze", data={"audio": (f, "recording.webm")},
                        content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["emotion"]["emotion"] in config.UNIFIED_EMOTIONS
    # Transcription is a separate request for the same recording
    rec = r.get_json()["recording_id"]
    assert client.post("/speech/transcribe", json={"recording_id": rec}).status_code == 200

    r = client.post("/text/analyze", json={"text": "i love this great day"})
    assert r.status_code == 200

    r = client.post("/fusion/run")
    assert r.status_code == 200
    assert sorted(r.get_json()["modalities_used"]) == ["text", "voice"]

    full = client.get("/results/full").get_json()
    assert full["has_any_data"] and full["fusion"] and full["voice"]["source"] == "microphone"
    assert full["transcription"] == "hello from the test"

    r = client.post("/explain/text/lime")  # existing LIME explanation still works
    assert r.status_code == 200 and r.get_json()

    pdf = client.get("/report/download")
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert pdf.data[:4] == b"%PDF" and len(pdf.data) > 5000


def test_failed_speech_analysis_is_not_saved(client, media_dir, no_network_transcription):
    with open(media_dir / "short.wav", "rb") as f:
        r = client.post("/speech/analyze", data={"audio": (f, "short.wav")}, content_type="multipart/form-data")
    assert r.status_code == 200
    assert r.get_json()["emotion"]["emotion"] is None
    assert client.get("/fusion/available-modalities").get_json()["voice"] is False


def test_report_requires_data(client):
    assert client.get("/report/download").status_code == 400


@fer_available
def test_report_with_webcam_and_behavior_data(client, real_face_detector, face_image):
    import time
    import routes.webcam_routes as wr
    import routes.behavior_routes as br
    wr.reset_live_state()
    br.reset_session_state()
    for i in range(3):
        wr.record_prediction(real_face_detector.predict(face_image), force_store=True)
    now = time.time()
    for i in range(20):
        br.record_frame_result({"timestamp": now - 2 + i * 0.1, "face_detected": True, "eye_contact": True,
                                "is_smiling": True, "blink_detected": False,
                                "head_pose": {"yaw": 0, "pitch": 0, "roll": 0}})
    assert client.post("/behavior/save").status_code == 200
    assert client.post("/fusion/run").status_code == 200
    pdf = client.get("/report/download")
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF"
    full = client.get("/results/full").get_json()
    assert full["face_video"]["source"] == "webcam"
    wr.reset_live_state()
    br.reset_session_state()
