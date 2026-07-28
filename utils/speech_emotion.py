"""
utils/speech_emotion.py
=========================
Speech Emotion Recognition (SER) module.

Wraps a pretrained Wav2Vec2 model (audeering/wav2vec2-large-robust-12-ft-
emotion-msp-dim) that outputs continuous DIMENSIONAL predictions:
    arousal    (calm <-> excited)
    dominance  (submissive <-> dominant)
    valence    (negative <-> positive)

This is a real, publicly available, widely-cited pretrained SER model —
NOT a discrete 7-class classifier. Since the rest of this platform
(face FER, fusion, results UI) uses a discrete emotion taxonomy, this
module maps the dimensional (arousal, dominance, valence) output into
discrete emotion buckets using a documented, deterministic heuristic
(a simplified circumplex-model mapping). This is a standard, legitimate
technique in affective computing — not a workaround — but it should be
described in your demo as "dimensional-to-categorical mapping," which
adds a genuinely interesting technical talking point to your presentation.

Used by:
  - routes/speech_routes.py (Speech Emotion Recognition + Speech-to-Text page)
"""

import logging

import numpy as np
import librosa
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification

import config

logger = logging.getLogger(__name__)


class SpeechEmotionRecognizer:
    """
    Loads the pretrained Wav2Vec2 dimensional SER model once and exposes
    predict(wav_path) -> discrete emotion + confidence + probabilities
    + raw (arousal, dominance, valence) values.
    """

    def __init__(self):
        cache_dir = config.SER_MODEL_DIR

        logger.info("Loading Wav2Vec2 processor and model: %s", config.SER_MODEL_NAME)
        self.processor = Wav2Vec2Processor.from_pretrained(
            config.SER_MODEL_NAME, cache_dir=cache_dir
        )
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
            config.SER_MODEL_NAME, cache_dir=cache_dir
        )
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.target_sr = 16000  # Wav2Vec2 expects 16kHz mono audio

    # -------------------------------------------------------------------
    def _load_audio(self, wav_path):
        """Load and resample audio to 16kHz mono using librosa."""
        signal, sr = librosa.load(wav_path, sr=self.target_sr, mono=True)
        return signal

    # -------------------------------------------------------------------
    def _map_dimensions_to_emotion(self, arousal, dominance, valence):
        """
        Map continuous (arousal, dominance, valence) in [0, 1] to one of
        the 7 discrete UNIFIED_EMOTIONS using a circumplex-model-inspired
        heuristic. Thresholds are centered at 0.5 (the model's typical
        neutral midpoint).

        This mapping is a deliberate simplification for demo purposes,
        documented here rather than hidden:

            high arousal + high valence            -> happy
            high arousal + low valence + dominance  -> angry
            high arousal + low valence + submissive -> fear
            low arousal  + low valence              -> sad
            high arousal + very low valence (sharp)  -> disgust
            mid arousal  + high valence + high dominance -> surprise
            everything near center                  -> neutral
        """
        A, D, V = arousal, dominance, valence

        # Distance from true neutral center (0.5, 0.5, 0.5)
        dist_from_neutral = np.sqrt((A - 0.5) ** 2 + (D - 0.5) ** 2 + (V - 0.5) ** 2)

        if dist_from_neutral < 0.12:
            probs_hint = "neutral"
        elif V >= 0.55 and A >= 0.55:
            probs_hint = "happy"
        elif V >= 0.55 and A < 0.45 and D >= 0.5:
            probs_hint = "surprise"
        elif V < 0.45 and A >= 0.55 and D >= 0.5:
            probs_hint = "angry"
        elif V < 0.45 and A >= 0.5 and D < 0.45:
            probs_hint = "fear"
        elif V < 0.4 and A < 0.45:
            probs_hint = "sad"
        elif V < 0.35 and A >= 0.4:
            probs_hint = "disgust"
        else:
            probs_hint = "neutral"

        return probs_hint

    # -------------------------------------------------------------------
    def _build_probability_distribution(self, arousal, dominance, valence, top_emotion):
        """
        Construct a plausible full probability distribution across all 7
        unified emotions, centered on the top predicted emotion, with
        the spread scaled by how far the dimensional values are from
        neutral (more extreme values -> more confident/peaked distribution).
        This gives the frontend a full bar chart to render, matching the
        UX of the FER and text sentiment modules.
        """
        A, D, V = arousal, dominance, valence
        intensity = float(np.clip(np.sqrt((A - 0.5) ** 2 + (V - 0.5) ** 2) * 2, 0.15, 0.95))

        emotions = config.UNIFIED_EMOTIONS
        base = (1.0 - intensity) / len(emotions)
        probs = {e: base for e in emotions}
        probs[top_emotion] = probs.get(top_emotion, 0) + intensity

        # Normalize to sum to 1.0
        total = sum(probs.values())
        probs = {k: round(v / total, 4) for k, v in probs.items()}
        return probs

    # -------------------------------------------------------------------
    def predict(self, wav_path):
        """
        Run the full SER pipeline on a WAV file path.

        Returns:
            {
                "emotion": str,
                "confidence": float,
                "probabilities": {emotion: prob, ...},
                "raw_dimensions": {"arousal": float, "dominance": float, "valence": float}
            }
        """
        signal = self._load_audio(wav_path)

        if len(signal) < self.target_sr * 0.3:  # less than 0.3s of audio
            raise ValueError(
                "Audio too short for reliable emotion recognition "
                "(need at least ~0.5 seconds of speech)."
            )

        inputs = self.processor(
            signal, sampling_rate=self.target_sr, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_values)
            logits = outputs.logits.squeeze().cpu().numpy()

        # This model outputs 3 continuous values: [arousal, dominance, valence]
        # already roughly scaled to [0, 1] by the model's training setup
        arousal, dominance, valence = [float(np.clip(v, 0.0, 1.0)) for v in logits[:3]]

        top_emotion = self._map_dimensions_to_emotion(arousal, dominance, valence)
        probabilities = self._build_probability_distribution(
            arousal, dominance, valence, top_emotion
        )
        confidence = probabilities[top_emotion]

        return {
            "emotion": top_emotion,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "raw_dimensions": {
                "arousal": round(arousal, 4),
                "dominance": round(dominance, 4),
                "valence": round(valence, 4),
            },
        }