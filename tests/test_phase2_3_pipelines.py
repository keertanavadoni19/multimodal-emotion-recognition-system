"""Phase 2/3: smile + behaviour, speech-to-text trimming, webcam->fusion, video audio, fusion."""

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import config
from tests.conftest import fer_available


# ------------------------------------------------------------------ smile
def _landmarks(mouth_width=50.0, corner_lift=0.0, mouth_open=2.0, roll_deg=0.0):
    """
    Synthetic Face Mesh landmarks (pixels in a 640x480 frame, normalised
    like MediaPipe). Inter-ocular (outer corner) distance = 90 px.
    corner_lift > 0 raises the mouth corners above the lip midline.
    """
    w, h = 640.0, 480.0
    pts = {i: (320.0, 240.0) for i in range(478)}
    cx, eye_y, mouth_y = 320.0, 200.0, 280.0
    pts[33] = (cx - 45, eye_y)
    pts[263] = (cx + 45, eye_y)
    pts[13] = (cx, mouth_y - mouth_open / 2)
    pts[14] = (cx, mouth_y + mouth_open / 2)
    pts[61] = (cx - mouth_width / 2, mouth_y - corner_lift)
    pts[291] = (cx + mouth_width / 2, mouth_y - corner_lift)
    th = np.radians(roll_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = []
    for i in range(478):
        p = rot @ (np.array(pts[i]) - [cx, 240.0]) + [cx, 240.0]
        out.append(SimpleNamespace(x=p[0] / w, y=p[1] / h, z=0.0))
    return out, int(w), int(h)


def test_neutral_closed_mouth_is_not_a_smile():
    """The old width/height rule called this a smile (ratio 25 >= 0.35)."""
    from utils.behavior_analysis import BehaviorAnalyzer, smile_geometry
    lm, w, h = _landmarks(mouth_width=50, corner_lift=0.0, mouth_open=2.0)
    width_ratio, lift = smile_geometry(lm, w, h)
    old_ratio = 50 / 2.0
    assert old_ratio >= 0.35  # old rule => "smiling"
    analyzer = BehaviorAnalyzer.__new__(BehaviorAnalyzer)
    analyzer.smile_baseline = None
    assert analyzer._is_smiling(width_ratio, lift) is False


def test_wide_raised_mouth_is_a_smile_and_roll_invariant():
    from utils.behavior_analysis import BehaviorAnalyzer, smile_geometry
    analyzer = BehaviorAnalyzer.__new__(BehaviorAnalyzer)
    analyzer.smile_baseline = None
    for roll in (0, 20, -25):
        lm, w, h = _landmarks(mouth_width=64, corner_lift=4.0, roll_deg=roll)
        width_ratio, lift = smile_geometry(lm, w, h)
        assert width_ratio == pytest.approx(64 / 90, abs=1e-3)
        assert lift == pytest.approx(4 / 90, abs=1e-3)
        assert analyzer._is_smiling(width_ratio, lift) is True


def test_wide_open_mouth_without_raised_corners_is_not_a_smile():
    from utils.behavior_analysis import BehaviorAnalyzer, smile_geometry
    analyzer = BehaviorAnalyzer.__new__(BehaviorAnalyzer)
    analyzer.smile_baseline = None
    lm, w, h = _landmarks(mouth_width=64, corner_lift=-3.0, mouth_open=2.0)
    assert analyzer._is_smiling(*smile_geometry(lm, w, h)) is False


def test_real_face_mesh_on_smiling_photo(face_image):
    from utils.behavior_analysis import BehaviorAnalyzer
    a = BehaviorAnalyzer(static_image_mode=True)
    try:
        r = a.analyze(face_image)
        assert r["face_detected"]
        assert r["is_smiling"] is True
        assert r["eye_contact"] is True
        assert abs(r["head_pose"]["yaw"]) < 10 and abs(r["head_pose"]["pitch"]) < 15
        # Rolling the image by 15 degrees must change roll by ~15 degrees.
        h, w = face_image.shape[:2]
        rot = cv2.warpAffine(face_image, cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0), (w, h))
        r2 = a.analyze(rot)
        assert abs((r2["head_pose"]["roll"] - r["head_pose"]["roll"]) + 15) < 5
        # A blank frame has no face
        assert a.analyze(np.zeros((480, 640, 3), np.uint8))["face_detected"] is False
    finally:
        a.close()


# ------------------------------------------------------- behaviour session
def _frame(t, face=True, eye=True, smile=False, blink=False, yaw=0.0):
    return {"timestamp": t, "face_detected": face, "eye_contact": eye, "is_smiling": smile,
            "blink_detected": blink, "head_pose": {"yaw": yaw, "pitch": 0.0, "roll": 0.0}}


def test_behavior_session_no_face_and_insufficient_data():
    from utils.behavior_analysis import BehaviorSession
    s = BehaviorSession()
    assert s.summary(now=0)["status"] == "no_face"
    for i in range(5):
        s.add(_frame(100 + i * 0.1, face=False))
    out = s.summary(now=101)
    assert out["status"] == "no_face" and out["eye_contact"] is None
    for i in range(3):
        s.add(_frame(101 + i * 0.1))
    out = s.summary(now=102)
    assert out["status"] == "insufficient_data"
    assert out["smile_ratio"] is None and out["blink_rate_per_min"] is None


def test_behavior_session_aggregates_real_measurements():
    from utils.behavior_analysis import BehaviorSession
    s = BehaviorSession()
    t0 = 1000.0
    n = 300  # 30 s at 10 fps
    for i in range(n):
        s.add(_frame(t0 + i * 0.1, eye=(i % 4 != 0), smile=(i < 60), blink=(i % 50 == 0 and i > 0),
                     yaw=5.0 if i % 2 else -5.0))
    out = s.summary(window_sec=0, now=t0 + 30)
    assert out["status"] == "ok"
    assert out["eye_contact_ratio"] == pytest.approx(0.75, abs=0.01)
    assert out["smile_ratio"] == pytest.approx(0.2, abs=0.01)
    assert out["blink_count"] == 5
    assert out["blink_rate_per_min"] == pytest.approx(5 / (29.9 / 60), rel=0.02)
    assert out["head_pose_std"]["yaw"] == pytest.approx(5.0, abs=0.1)
    assert out["head_movement_deg"] == pytest.approx(10.0, abs=0.1)
    assert out["face_presence_ratio"] == 1.0
    # Windowing: only the last 10 s
    out10 = s.summary(window_sec=10, now=t0 + 30)
    assert out10["frames_analyzed"] == 100 and out10["smile_ratio"] == 0.0


def test_behavior_save_refuses_without_face_data(client):
    r = client.post("/behavior/save")
    assert r.status_code == 400
    assert r.get_json()["snapshot"]["status"] == "no_face"


def test_behavior_save_stores_aggregated_summary(client):
    import routes.behavior_routes as br
    br.reset_session_state()
    now = time.time()
    for i in range(30):
        br.record_frame_result(_frame(now - 3 + i * 0.1, smile=True))
    r = client.post("/behavior/save")
    assert r.status_code == 200
    data = client.get("/results/full").get_json()
    assert data["behavior"]["smile_ratio"] == 1.0
    assert data["behavior"]["status"] == "ok"
    latest = client.get("/behavior/latest").get_json()
    assert latest["summary"]["face_frames"] == 30
    br.reset_session_state()


# --------------------------------------------------------- speech-to-text
def test_transcription_keeps_the_start_of_the_recording(media_dir, monkeypatch):
    import utils.speech_to_text as stt
    captured = {}

    def fake_google(audio_data, language=None):
        captured["bytes"] = len(audio_data.frame_data)
        captured["rate"] = audio_data.sample_rate
        captured["width"] = audio_data.sample_width
        return "ok"

    monkeypatch.setattr(stt._recognizer, "recognize_google", fake_google)
    out = stt.transcribe_audio(str(media_dir / "speech.wav"))
    assert out["success"]
    seconds = captured["bytes"] / (captured["rate"] * captured["width"])
    assert seconds == pytest.approx(2.0, abs=0.01)  # previously ~1.5 s (first 0.5 s dropped)


# ------------------------------------------------------- audio conversion
def test_convert_to_wav_from_browser_webm(media_dir, tmp_path):
    from utils.audio_utils import convert_to_wav, wav_duration_sec
    out = convert_to_wav(str(media_dir / "speech.webm"), str(tmp_path / "x.wav"))
    import soundfile as sf
    info = sf.info(out)
    assert info.samplerate == 16000 and info.channels == 1
    assert wav_duration_sec(out) == pytest.approx(2.0, abs=0.1)


def test_convert_to_wav_reports_missing_audio(media_dir, tmp_path):
    from utils.audio_utils import convert_to_wav, NoAudioStreamError
    with pytest.raises(NoAudioStreamError):
        convert_to_wav(str(media_dir / "no_audio.mp4"), str(tmp_path / "y.wav"))


# ------------------------------------------------- webcam results -> fusion
@fer_available
def test_live_webcam_results_are_saved_and_fused(client, real_face_detector, face_image):
    import routes.webcam_routes as wr
    from utils.session_store import SessionStore
    wr.reset_live_state()
    t = time.time()
    for i in range(5):
        wr.record_prediction(real_face_detector.predict(face_image), now=t + i * 0.3)
    wr.save_live_summary()
    stored = SessionStore().get_modality_result("face_webcam")
    assert stored["source"] == "webcam"
    assert stored["dominant_emotion"] == "happy"
    assert stored["face_frames"] == 5
    assert all("timestamp" in e for e in stored["timeline"])

    avail = client.get("/fusion/available-modalities").get_json()
    assert avail["face"] is True and avail["details"]["face"]["source"] == "webcam"
    fused = client.post("/fusion/run").get_json()
    assert fused["modalities_used"] == ["face"]
    assert fused["final_emotion"] == "happy"
    assert fused["face_source"] == "webcam"
    assert client.post("/webcam/save").status_code == 200
    wr.reset_live_state()


def test_webcam_without_face_does_not_store_result(client):
    import routes.webcam_routes as wr
    from utils.session_store import SessionStore
    wr.reset_live_state()
    no_face = {"face_detected": False, "emotion": None, "confidence": 0.0, "probabilities": {}, "bbox": None}
    wr.record_prediction(no_face, force_store=True)
    assert SessionStore().get_modality_result("face_webcam") is None
    assert client.post("/webcam/save").status_code == 400
    wr.reset_live_state()


# ------------------------------------------------------- uploaded video
@fer_available
def test_process_video_runs_face_and_audio_pipelines(media_dir, real_face_detector, tiny_ser):
    from utils.video_processor import process_video
    transcribed = []
    out = process_video(str(media_dir / "with_audio.mp4"), real_face_detector,
                        ser_getter=lambda: tiny_ser,
                        transcribe_fn=lambda p: transcribed.append(p) or
                        {"text": "hi", "success": True, "error": None})
    s = out["summary"]
    assert s["dominant_emotion"] == "happy"
    assert s["total_sampled_frames"] >= 2
    assert s["audio_status"] == "ok"
    assert s["voice_emotion"] in config.UNIFIED_EMOTIONS
    assert s["transcription"] == "hi"
    assert len(transcribed) == 1
    import soundfile as sf
    info = sf.info(transcribed[0])
    assert info.samplerate == 16000 and info.frames / info.samplerate == pytest.approx(2.0, abs=0.15)


@fer_available
def test_process_video_without_audio_track(media_dir, real_face_detector, tiny_ser):
    from utils.video_processor import process_video
    out = process_video(str(media_dir / "no_audio.mp4"), real_face_detector,
                        ser_getter=lambda: tiny_ser, transcribe_fn=lambda p: pytest.fail("no audio"))
    assert out["summary"]["audio_status"] == "no_audio"
    assert out["summary"]["voice_emotion"] is None
    assert out["summary"]["dominant_emotion"] == "happy"


@fer_available
def test_video_upload_route_end_to_end(client, media_dir, no_network_transcription):
    with open(media_dir / "with_audio.mp4", "rb") as f:
        r = client.post("/video/upload", data={"video": (f, "clip.mp4")},
                        content_type="multipart/form-data")
    assert r.status_code == 200
    job = r.get_json()["job_id"]
    for _ in range(300):
        st = client.get(f"/video/status/{job}").get_json()
        if st["status"] != "processing":
            break
        time.sleep(0.1)
    assert st["status"] == "completed", st
    tl = client.get(f"/video/timeline/{job}").get_json()
    assert set(tl["summary"]["saved_for_fusion"]) == {"face", "voice", "transcription"}
    full = client.get("/results/full").get_json()
    assert full["face_video"]["source"] == "video"
    assert full["voice"]["source"] == "video"
    assert full["transcription"] == "hello from the test"
    fused = client.post("/fusion/run").get_json()
    assert sorted(fused["modalities_used"]) == ["face", "voice"]


def test_video_upload_rejects_bad_extension(client):
    import io
    r = client.post("/video/upload", data={"video": (io.BytesIO(b"x"), "a.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


# ----------------------------------------------------------------- fusion
def _voice(emotion="sad"):
    probs = {e: 0.05 for e in config.UNIFIED_EMOTIONS}
    probs[emotion] = 0.7
    return {"emotion": emotion, "confidence": 0.7, "probabilities": probs}


def test_fusion_missing_modalities_and_renormalised_weights():
    from utils.fusion_engine import FusionEngine
    out = FusionEngine().fuse(voice_result=_voice("sad"),
                              text_result={"sentiment": "NEGATIVE", "confidence": 0.9, "unified_emotion": "sad"})
    assert out["final_emotion"] == "sad"
    assert sorted(out["modalities_used"]) == ["text", "voice"]
    assert sorted(out["modalities_missing"]) == ["behavior", "face"]
    assert out["modality_status"]["face"]["status"] == "missing"
    assert sum(out["weights_applied"].values()) == pytest.approx(1.0, abs=1e-3)
    assert out["weights_applied"]["voice"] == pytest.approx(0.5, abs=1e-3)


def test_fusion_excludes_invalid_and_stale_results():
    from utils.fusion_engine import FusionEngine
    now = 10_000.0
    out = FusionEngine().fuse(
        face_result={"dominant_emotion": None, "emotion_distribution": {}},
        voice_result={"emotion": None, "probabilities": {}, "error": "too short"},
        text_result={"sentiment": "POSITIVE", "confidence": 0.95, "unified_emotion": "happy"},
        behavior_result={"status": "insufficient_data", "face_detected": True},
        timestamps={"text": now - 5}, now=now)
    assert out["modalities_used"] == ["text"]
    for m in ("face", "voice", "behavior"):
        assert out["modality_status"][m]["status"] == "invalid"
    with pytest.raises(ValueError):
        FusionEngine().fuse(text_result={"sentiment": "POSITIVE", "confidence": 0.9, "unified_emotion": "happy"},
                            timestamps={"text": now - 100}, max_age_sec=60, now=now)


def test_fusion_with_nothing_raises():
    from utils.fusion_engine import FusionEngine
    with pytest.raises(ValueError):
        FusionEngine().fuse()


def test_fusion_uses_mean_face_probabilities():
    from utils.fusion_engine import FusionEngine
    face = {"dominant_emotion": "happy", "emotion_distribution": {"happy": 3},
            "mean_probabilities": {"happy": 0.4, "neutral": 0.6}}
    out = FusionEngine().fuse(face_result=face)
    assert out["final_emotion"] == "neutral"


def test_fusion_route_without_data_and_with_only_invalid_data(client):
    from utils.session_store import SessionStore
    assert client.post("/fusion/run").status_code == 400
    SessionStore().set_modality_result("behavior", {"status": "no_face"})
    r = client.post("/fusion/run")
    assert r.status_code == 400 and "No valid" in r.get_json()["error"]


def test_select_face_result_prefers_newest():
    from utils.fusion_engine import select_face_result
    from utils.session_store import SessionStore
    s = SessionStore()
    s.clear_all()
    s.set_modality_result("face_webcam", {"dominant_emotion": "sad", "source": "webcam"})
    time.sleep(0.01)
    s.set_modality_result("face_video", {"dominant_emotion": "happy", "source": "video"})
    assert select_face_result(s)[0]["source"] == "video"
    time.sleep(0.01)
    s.set_modality_result("face_webcam", {"dominant_emotion": "sad", "source": "webcam"})
    assert select_face_result(s)[0]["source"] == "webcam"
    s.clear_all()
