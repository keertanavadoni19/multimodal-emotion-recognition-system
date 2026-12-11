"""
Shared pytest fixtures.

Model policy for tests
----------------------
* Facial emotion (mini_XCEPTION) and MediaPipe tests use the REAL models
  when available (FER file downloaded by `python download_models.py`);
  otherwise those tests are skipped.
* The Hugging Face models (Wav2Vec2 SER ~1.2 GB, DistilBERT) are replaced by
  TINY, randomly-initialised checkpoints with the SAME architecture/classes.
  They exercise the real loading + inference code paths (feature extractor,
  EmotionModel, regression head, tokenizer, softmax ...) but their outputs
  are meaningless, so tests only check structure/behaviour, never accuracy.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import config  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny model checkpoints
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def tiny_ser_dir(tmp_path_factory):
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor
    from utils.speech_emotion import EmotionModel

    d = str(tmp_path_factory.mktemp("tiny_ser"))
    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=37,
        conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 8),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        num_labels=3, final_dropout=0.1,
        id2label={0: "arousal", 1: "dominance", 2: "valence"},
        label2id={"arousal": 0, "dominance": 1, "valence": 2},
    )
    EmotionModel(cfg).save_pretrained(d)
    Wav2Vec2FeatureExtractor(sampling_rate=16000, do_normalize=True,
                             return_attention_mask=False).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_text_dir(tmp_path_factory):
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

    d = str(tmp_path_factory.mktemp("tiny_text"))
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "i", "love", "hate", "this", "is",
             "great", "terrible", "day", "a", "the", "good", "bad", "very", "not", "happy"]
    vocab = os.path.join(d, "vocab.txt")
    with open(vocab, "w") as f:
        f.write("\n".join(words))
    DistilBertTokenizerFast(vocab_file=vocab).save_pretrained(d)
    cfg = DistilBertConfig(vocab_size=len(words), dim=32, n_layers=1, n_heads=2, hidden_dim=37,
                           max_position_embeddings=64,
                           id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1})
    DistilBertForSequenceClassification(cfg).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_ser(tiny_ser_dir):
    from utils.speech_emotion import SpeechEmotionRecognizer
    return SpeechEmotionRecognizer(model_name=tiny_ser_dir, cache_dir=None)


@pytest.fixture(scope="session")
def tiny_text(tiny_text_dir):
    from utils.text_sentiment import TextSentimentAnalyzer
    return TextSentimentAnalyzer(model_name=tiny_text_dir, cache_dir=None)


fer_available = pytest.mark.skipif(
    not os.path.exists(config.FER_MODEL_PATH),
    reason="FER model not downloaded (run python download_models.py)",
)


@pytest.fixture(scope="session")
def real_face_detector():
    if not os.path.exists(config.FER_MODEL_PATH):
        pytest.skip("FER model not downloaded")
    from utils.face_emotion import FaceEmotionDetector
    return FaceEmotionDetector()


# ---------------------------------------------------------------------------
# Media fixtures (generated locally with ffmpeg)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def face_image():
    """A real photo of a smiling, camera-facing person (scikit-image sample)."""
    import cv2
    from skimage import data
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="session")
def face_jpeg(face_image):
    import cv2
    ok, buf = cv2.imencode(".jpg", face_image)
    assert ok
    return buf.tobytes()


def _ffmpeg():
    from utils.audio_utils import get_ffmpeg_exe
    return get_ffmpeg_exe()


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory, face_image):
    import cv2
    d = tmp_path_factory.mktemp("media")
    cv2.imwrite(str(d / "face.png"), face_image)

    # 2 s "speech-like" signal: amplitude-modulated harmonic tone.
    sr = 16000
    t = np.arange(int(2.0 * sr)) / sr
    sig = 0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    sig += 0.1 * np.sin(2 * np.pi * 360 * t)
    import soundfile as sf
    sf.write(str(d / "speech.wav"), sig.astype(np.float32), sr)
    sf.write(str(d / "short.wav"), sig[: int(0.2 * sr)].astype(np.float32), sr)
    sf.write(str(d / "silent.wav"), np.zeros(sr, dtype=np.float32), sr)

    ff = _ffmpeg()
    run = lambda args: subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y"] + args, check=True)
    # Video WITH audio: still image of a face + the tone
    run(["-loop", "1", "-i", str(d / "face.png"), "-i", str(d / "speech.wav"),
         "-t", "3", "-r", "10", "-vf", "scale=512:512,format=yuv420p",
         "-c:v", "libx264", "-c:a", "aac", "-shortest", str(d / "with_audio.mp4")])
    # Video WITHOUT audio
    run(["-loop", "1", "-i", str(d / "face.png"), "-t", "2", "-r", "10",
         "-vf", "scale=512:512,format=yuv420p", "-c:v", "libx264", "-an", str(d / "no_audio.mp4")])
    # Compressed audio like a browser would send
    run(["-i", str(d / "speech.wav"), "-c:a", "libopus", str(d / "speech.webm")])
    return d


# ---------------------------------------------------------------------------
# Flask app with the (real FER + tiny HF) models registered
# ---------------------------------------------------------------------------
@pytest.fixture()
def app(tiny_ser, tiny_text):
    from utils import model_registry
    from utils.session_store import SessionStore
    from app import create_app
    from routes import api_routes

    model_registry.clear()
    if os.path.exists(config.FER_MODEL_PATH):
        model_registry.get_face_detector()
    model_registry.set_instance("ser", tiny_ser)
    model_registry.set_instance("text", tiny_text)
    SessionStore().clear_all()
    api_routes.sessions.clear()

    flask_app = create_app()
    flask_app.config["TESTING"] = True
    yield flask_app
    SessionStore().clear_all()
    api_routes.sessions.clear()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def no_network_transcription(monkeypatch):
    """Replace Google Web Speech with a recorder (no network in tests)."""
    calls = []

    def fake(wav_path):
        calls.append(wav_path)
        return {"text": "hello from the test", "success": True, "error": None}

    import routes.video_routes as vr
    import routes.speech_routes as sr_
    import utils.speech_to_text as stt
    monkeypatch.setattr(vr, "transcribe_audio", fake)
    monkeypatch.setattr(sr_, "transcribe_audio", fake)
    monkeypatch.setattr(stt, "transcribe_audio", fake)
    return calls
