"""
utils/fusion_engine.py
========================
Feature Fusion module.

Combines independent modality predictions (face/video emotion, voice
emotion, text sentiment, behavioral snapshot) into a single unified
final prediction using WEIGHTED LATE FUSION — i.e. each modality
independently produces its own probability distribution over the same
7-class UNIFIED_EMOTIONS taxonomy, and we combine those distributions
via a weighted sum (config.FUSION_WEIGHTS), re-normalizing weights
across whichever modalities actually have data available.

This is a real, standard, well-documented multimodal fusion technique
(as opposed to early/feature-level fusion, which would require jointly
training a single model on concatenated raw features — out of scope
for a one-day pretrained-models build, and worth stating clearly in
your demo/report as a deliberate architectural choice).

Used by:
  - routes/fusion_routes.py (Feature Fusion page)
"""

import logging

import numpy as np

import config

logger = logging.getLogger(__name__)


class FusionEngine:
    """
    Stateless fusion engine. Call fuse(...) with whatever modality
    results are currently available (None for missing modalities).
    """

    def __init__(self):
        self.unified_emotions = config.UNIFIED_EMOTIONS
        self.base_weights = config.FUSION_WEIGHTS  # {"face":.., "voice":.., "text":.., "behavior":..}

    # -------------------------------------------------------------------
    def _face_to_distribution(self, face_result):
        """
        Extract a probability distribution over UNIFIED_EMOTIONS from the
        Upload Video module's result (which stores an emotion_distribution
        histogram across sampled frames, plus a dominant_emotion).
        """
        if not face_result:
            return None

        dist_counts = face_result.get("emotion_distribution") or {}
        if not dist_counts:
            return None

        total = sum(dist_counts.values())
        if total == 0:
            return None

        probs = {e: 0.0 for e in self.unified_emotions}
        for emotion, count in dist_counts.items():
            if emotion in probs:
                probs[emotion] = count / total

        return probs

    # -------------------------------------------------------------------
    def _voice_to_distribution(self, voice_result):
        """Extract the SER module's probability distribution directly (already unified-taxonomy)."""
        if not voice_result:
            return None
        probs = voice_result.get("probabilities")
        if not probs:
            return None
        return {e: float(probs.get(e, 0.0)) for e in self.unified_emotions}

    # -------------------------------------------------------------------
    def _text_to_distribution(self, text_result):
        """
        Text sentiment is binary (POSITIVE/NEGATIVE) with a mapped
        unified_emotion. We build a soft distribution: put most mass on
        the mapped unified_emotion, scaled by confidence, and spread the
        rest across "neutral" + the opposite-valence emotions.
        """
        if not text_result:
            return None

        confidence = text_result.get("confidence", 0.5)
        unified_emotion = text_result.get("unified_emotion")
        sentiment = text_result.get("sentiment")

        if not unified_emotion:
            return None

        probs = {e: 0.0 for e in self.unified_emotions}

        # Primary mass on the mapped emotion, scaled by model confidence
        probs[unified_emotion] = confidence

        # Distribute remaining probability mass across plausible alternates
        remaining = 1.0 - confidence
        if sentiment == "POSITIVE":
            alt_emotions = ["surprise", "neutral"]
        else:
            alt_emotions = ["sad", "angry", "fear", "disgust", "neutral"]

        # Only spread across alternates that aren't already the primary
        alt_emotions = [e for e in alt_emotions if e != unified_emotion]
        if alt_emotions:
            share = remaining / len(alt_emotions)
            for e in alt_emotions:
                probs[e] += share
        else:
            probs["neutral"] += remaining

        # Normalize (safety net in case of float drift)
        total = sum(probs.values())
        if total > 0:
            probs = {k: v / total for k, v in probs.items()}

        return probs

    # -------------------------------------------------------------------
    def _behavior_to_distribution(self, behavior_result):
        """
        Behavior doesn't predict emotion labels directly — it predicts
        engagement/affect-adjacent signals (eye contact, smiling, blink
        rate). We convert these into a soft emotional "lean" as a proxy
        signal for fusion:

            smiling + eye contact         -> lean happy
            no eye contact + high blink   -> lean fear / discomfort
            no smiling + eye contact      -> lean neutral
            otherwise                     -> neutral-dominant

        This is explicitly a heuristic proxy signal, not a trained
        classifier — documented here and reflected with a lower fusion
        weight (config.FUSION_WEIGHTS["behavior"] = 0.15) so it nudges
        the final prediction rather than dominating it.
        """
        if not behavior_result:
            return None

        is_smiling = behavior_result.get("is_smiling", False)
        eye_contact = behavior_result.get("eye_contact", False)
        blink_rate = behavior_result.get("blink_rate_per_min", 15.0)

        probs = {e: 0.05 for e in self.unified_emotions}  # small uniform floor

        if is_smiling and eye_contact:
            probs["happy"] += 0.6
            probs["neutral"] += 0.1
        elif is_smiling and not eye_contact:
            probs["happy"] += 0.35
            probs["neutral"] += 0.2
        elif not is_smiling and eye_contact:
            probs["neutral"] += 0.5
        else:
            probs["neutral"] += 0.3
            if blink_rate > 25:  # elevated blink rate can correlate with anxiety/stress
                probs["fear"] += 0.2
                probs["sad"] += 0.1

        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        return probs

    # -------------------------------------------------------------------
    def fuse(self, face_result=None, voice_result=None, text_result=None, behavior_result=None):
        """
        Combine all available modality distributions using re-normalized
        weighted late fusion.

        Returns:
            {
                "final_emotion": str,
                "final_sentiment": "POSITIVE" | "NEGATIVE" | "NEUTRAL",
                "confidence": float,
                "unified_probabilities": {emotion: prob, ...},
                "modality_breakdown": {
                    "face": {...} or None,
                    "voice": {...} or None,
                    "text": {...} or None,
                    "behavior": {...} or None,
                },
                "modalities_used": [list of modality names actually included],
                "weights_applied": {modality: normalized_weight, ...}
            }
        """
        distributions = {
            "face": self._face_to_distribution(face_result),
            "voice": self._voice_to_distribution(voice_result),
            "text": self._text_to_distribution(text_result),
            "behavior": self._behavior_to_distribution(behavior_result),
        }

        available = {k: v for k, v in distributions.items() if v is not None}

        if not available:
            raise ValueError("No valid modality distributions available for fusion.")

        # Re-normalize base weights across only the available modalities
        raw_weight_sum = sum(self.base_weights[m] for m in available.keys())
        normalized_weights = {
            m: self.base_weights[m] / raw_weight_sum for m in available.keys()
        }

        # Weighted sum of probability distributions
        fused_probs = {e: 0.0 for e in self.unified_emotions}
        for modality, dist in available.items():
            w = normalized_weights[modality]
            for emotion in self.unified_emotions:
                fused_probs[emotion] += w * dist.get(emotion, 0.0)

        # Normalize final distribution (safety net)
        total = sum(fused_probs.values())
        if total > 0:
            fused_probs = {k: round(v / total, 4) for k, v in fused_probs.items()}

        final_emotion = max(fused_probs, key=fused_probs.get)
        confidence = fused_probs[final_emotion]

        # Map final unified emotion to a coarse sentiment label for the Results page
        positive_emotions = {"happy", "surprise"}
        negative_emotions = {"sad", "angry", "fear", "disgust"}
        if final_emotion in positive_emotions:
            final_sentiment = "POSITIVE"
        elif final_emotion in negative_emotions:
            final_sentiment = "NEGATIVE"
        else:
            final_sentiment = "NEUTRAL"

        return {
            "final_emotion": final_emotion,
            "final_sentiment": final_sentiment,
            "confidence": round(float(confidence), 4),
            "unified_probabilities": fused_probs,
            "modality_breakdown": {
                "face": distributions["face"],
                "voice": distributions["voice"],
                "text": distributions["text"],
                "behavior": distributions["behavior"],
            },
            "modalities_used": list(available.keys()),
            "weights_applied": {k: round(v, 4) for k, v in normalized_weights.items()},
        }