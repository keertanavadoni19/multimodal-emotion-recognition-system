"""
utils/speech_emotion.py
=========================
Speech Emotion Recognition (SER) module.

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
  * wav2vec2-large-robust pruned to 12 transformer layers, fine-tuned on
    MSP-Podcast for DIMENSIONAL emotion regression.
  * Input: raw 16 kHz mono waveform.
  * Output: pooled hidden states + 3 regression "logits" in the order
    [arousal, dominance, valence], each roughly in the range 0...1
    (see https://github.com/audeering/w2v2-how-to).
  * Licence: CC BY-NC-SA 4.0 (non-commercial use only).

BUG FIXED
---------
The previous code loaded this checkpoint with
``Wav2Vec2ForSequenceClassification``. That class expects a ``projector``
layer plus a ``classifier`` Linear layer, while this checkpoint stores a
regression head named ``classifier.dense`` / ``classifier.out_proj``. The
mismatching weights were silently skipped and transformers RANDOMLY
initialised the head, so every prediction was noise.

We now rebuild the architecture published with the model (Wav2Vec2Model
encoder -> mean pooling over time -> RegressionHead: dropout, dense, tanh,
dropout, out_proj) and refuse to start if any head weight is missing from
the checkpoint, so a random head can never be used again.

Dimensional -> categorical mapping
----------------------------------
The rest of the platform uses 7 discrete emotions. The real model outputs
(A, D, V) are converted to a distribution with a softmax over negative
distances to emotion prototypes (config.SER_PAD_PROTOTYPES). The result is
labelled ``probability_source = "dimensional_mapping"`` - it is a
transparent heuristic on top of real model outputs, not a 7-class model.
"""

import logging

import numpy as np
import librosa
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

import config

logger = logging.getLogger(__name__)

DIMENSION_ORDER = ("arousal", "dominance", "valence")
MIN_AUDIO_SECONDS = 0.5


class RegressionHead(nn.Module):
    """Regression head as published with the audeering model."""

    def __init__(self, model_config):
        super().__init__()
        self.dense = nn.Linear(model_config.hidden_size, model_config.hidden_size)
        self.dropout = nn.Dropout(model_config.final_dropout)
        self.out_proj = nn.Linear(model_config.hidden_size, model_config.num_labels)

    def forward(self, features):
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class EmotionModel(Wav2Vec2PreTrainedModel):
    """wav2vec2 encoder + mean pooling + regression head (A, D, V)."""

    def __init__(self, model_config):
        super().__init__(model_config)
        self.config = model_config
        self.wav2vec2 = Wav2Vec2Model(model_config)
        self.classifier = RegressionHead(model_config)
        self.post_init()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)
        return hidden_states, logits


def load_emotion_model(name_or_path, cache_dir=None):
    """
    Load EmotionModel and verify that NO head weight was randomly
    initialised. Raises RuntimeError otherwise.
    """
    model, info = EmotionModel.from_pretrained(
        name_or_path, cache_dir=cache_dir, output_loading_info=True
    )
    missing = [k for k in info.get("missing_keys", []) if "masked_spec_embed" not in k]
    head_missing = [k for k in missing if k.startswith("classifier.")]
    if head_missing or missing:
        raise RuntimeError(
            "Speech emotion checkpoint does not match the expected architecture; "
            f"missing weights would be randomly initialised: {missing[:10]}"
        )
    if model.config.num_labels != 3:
        raise RuntimeError(
            f"Expected 3 regression outputs (arousal, dominance, valence), "
            f"got num_labels={model.config.num_labels}"
        )
    unexpected = info.get("unexpected_keys", [])
    if unexpected:
        logger.info("Ignoring unused checkpoint weights: %s", unexpected[:10])
    return model


def dimensions_to_distribution(arousal, dominance, valence):
    """
    Map (A, D, V) in [0, 1] to a probability distribution over
    config.UNIFIED_EMOTIONS using softmax(-distance / T) to prototype points.
    Returns (distribution_dict, top_emotion).
    """
    point = np.array([arousal, dominance, valence], dtype=np.float64)
    shrink = config.SER_PROTOTYPE_SHRINK
    names, dists = [], []
    for emotion in config.UNIFIED_EMOTIONS:
        p, a, d = config.SER_PAD_PROTOTYPES[emotion]
        # PAD in [-1, 1] -> model space [0, 1], shrunk toward the centre
        proto = 0.5 + 0.5 * shrink * np.array([a, d, p], dtype=np.float64)
        names.append(emotion)
        dists.append(np.linalg.norm(point - proto))
    logits = -np.array(dists) / config.SER_SOFTMAX_TEMPERATURE
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    distribution = {n: round(float(p), 4) for n, p in zip(names, probs)}
    top = names[int(np.argmax(probs))]
    return distribution, top


class SpeechEmotionRecognizer:
    """
    Loads the pretrained dimensional SER model once and exposes
    predict(wav_path) / predict_signal(signal).
    """

    def __init__(self, model_name=None, cache_dir=None):
        model_name = model_name or config.SER_MODEL_NAME
        cache_dir = cache_dir if cache_dir is not None else config.SER_MODEL_DIR

        logger.info("Loading Wav2Vec2 feature extractor and model: %s", model_name)
        # Only the feature extractor (normalisation, 16 kHz) is needed - the
        # tokenizer part of Wav2Vec2Processor is for CTC speech recognition.
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = load_emotion_model(model_name, cache_dir=cache_dir)
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.target_sr = 16000

        id2label = getattr(self.model.config, "id2label", None) or {}
        labels = [str(id2label.get(i, "")).lower() for i in range(3)]
        self.dimension_order = tuple(labels) if set(labels) == set(DIMENSION_ORDER) else DIMENSION_ORDER

    # -------------------------------------------------------------------
    def _load_audio(self, wav_path):
        signal, _ = librosa.load(wav_path, sr=self.target_sr, mono=True)
        return signal

    # -------------------------------------------------------------------
    def predict_dimensions(self, signal):
        """Run the model on a 16 kHz mono float signal -> dict of A/D/V."""
        signal = np.asarray(signal, dtype=np.float32)
        inputs = self.processor(signal, sampling_rate=self.target_sr, return_tensors="pt")
        input_values = inputs["input_values"].to(self.device)
        with torch.no_grad():
            _, logits = self.model(input_values)
        values = logits[0].detach().cpu().numpy().astype(float)
        return {name: float(v) for name, v in zip(self.dimension_order, values)}

    # -------------------------------------------------------------------
    def predict_dimensions_batch(self, signals, batch_size=4):
        """
        Run the model on several equal-length 16 kHz signals at once
        (used by SHAP/LIME, which evaluate masked copies of one clip).
        Returns an (N, 3) array ordered (arousal, dominance, valence).
        """
        signals = [np.asarray(s, dtype=np.float32) for s in signals]
        out = []
        for i in range(0, len(signals), batch_size):
            chunk = signals[i:i + batch_size]
            inputs = self.processor(chunk, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
            with torch.no_grad():
                _, logits = self.model(inputs["input_values"].to(self.device))
            values = logits.detach().cpu().numpy().astype(float)
            for row in values:
                named = dict(zip(self.dimension_order, row))
                out.append([named[k] for k in DIMENSION_ORDER])
        return np.asarray(out, dtype=float)

    # -------------------------------------------------------------------
    def predict_signal(self, signal):
        if len(signal) < self.target_sr * MIN_AUDIO_SECONDS:
            raise ValueError(
                "Audio too short for reliable emotion recognition "
                f"(need at least {MIN_AUDIO_SECONDS} seconds of speech)."
            )
        if float(np.max(np.abs(signal))) < 1e-4:
            raise ValueError("Audio is silent - no speech detected.")

        raw = self.predict_dimensions(signal)
        arousal, dominance, valence = (
            float(np.clip(raw[k], 0.0, 1.0)) for k in DIMENSION_ORDER
        )
        probabilities, top_emotion = dimensions_to_distribution(arousal, dominance, valence)

        return {
            "emotion": top_emotion,
            "confidence": probabilities[top_emotion],
            "probabilities": probabilities,
            "probability_source": "dimensional_mapping",
            "raw_dimensions": {
                "arousal": round(arousal, 4),
                "dominance": round(dominance, 4),
                "valence": round(valence, 4),
            },
            "duration_sec": round(len(signal) / self.target_sr, 2),
        }

    # -------------------------------------------------------------------
    def predict(self, wav_path):
        """
        Returns:
            {
                "emotion": str,
                "confidence": float,
                "probabilities": {emotion: prob, ...},
                "probability_source": "dimensional_mapping",
                "raw_dimensions": {"arousal", "dominance", "valence"},
                "duration_sec": float
            }
        """
        return self.predict_signal(self._load_audio(wav_path))
