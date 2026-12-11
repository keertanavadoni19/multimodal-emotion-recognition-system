"""
utils/text_sentiment.py
=========================
Text Sentiment Analysis module.

Wraps a pretrained DistilBERT SST-2 sentiment classifier
(distilbert-base-uncased-finetuned-sst-2-english) — a well-known,
reliable, binary (POSITIVE/NEGATIVE) sentiment model from HuggingFace.

Since the rest of the platform (face FER, speech SER, fusion) uses a
7-class unified emotion taxonomy, this module also maps the binary
sentiment + confidence into a best-guess unified emotion, so text can
participate meaningfully in Feature Fusion alongside face/voice/behavior.

Used by:
  - routes/text_routes.py    (Text Sentiment Analysis page)
  - utils/explainability.py  (SHAP + LIME text explanations reuse this model)
"""

import logging

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import config

logger = logging.getLogger(__name__)


class TextSentimentAnalyzer:
    """
    Loads the pretrained DistilBERT SST-2 model once and exposes
    predict(text) -> sentiment label + confidence + probabilities +
    mapped unified emotion.
    """

    def __init__(self, model_name=None, cache_dir=None):
        model_name = model_name or config.TEXT_SENTIMENT_MODEL_NAME
        cache_dir = cache_dir if cache_dir is not None else config.TEXT_MODEL_DIR

        logger.info("Loading DistilBERT tokenizer + model: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=cache_dir)
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # SST-2 label order from the model config: 0 = NEGATIVE, 1 = POSITIVE
        self.id2label = self.model.config.id2label

    # -------------------------------------------------------------------
    def _map_to_unified_emotion(self, sentiment_label, confidence):
        """
        Map binary sentiment + confidence to one of the 7 UNIFIED_EMOTIONS
        used across face/voice/fusion. This is a deliberate, documented
        simplification (binary sentiment cannot truly distinguish "angry"
        from "sad", for example) — we use confidence as a rough proxy for
        intensity, and default to the most common real-world mapping:

            POSITIVE, high confidence   -> happy
            POSITIVE, lower confidence  -> neutral (leaning positive)
            NEGATIVE, high confidence   -> sad
            NEGATIVE, lower confidence  -> neutral (leaning negative)

        Note: text alone cannot reliably distinguish sad/angry/fear/disgust
        without more context — that nuance is exactly what the Feature
        Fusion module (combining text with face/voice/behavior) is
        designed to resolve, which is a legitimate and interesting point
        to make in your demo about WHY multimodal fusion adds value over
        text sentiment alone.
        """
        if sentiment_label == "POSITIVE":
            return "happy" if confidence >= 0.75 else "neutral"
        else:
            return "sad" if confidence >= 0.75 else "neutral"

    # -------------------------------------------------------------------
    def predict(self, text: str) -> dict:
        """
        Run sentiment classification on a piece of text.

        Returns:
            {
                "sentiment": "POSITIVE" | "NEGATIVE",
                "confidence": float,
                "probabilities": {"POSITIVE": float, "NEGATIVE": float},
                "unified_emotion": str   # mapped for fusion compatibility
            }
        """
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512, padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.squeeze()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        probabilities = {
            self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)
        }

        top_label = max(probabilities, key=probabilities.get)
        confidence = probabilities[top_label]

        unified_emotion = self._map_to_unified_emotion(top_label, confidence)

        return {
            "sentiment": top_label,
            "confidence": round(confidence, 4),
            "probabilities": probabilities,
            "unified_emotion": unified_emotion,
        }

    # -------------------------------------------------------------------
    def predict_proba_batch(self, texts: list) -> "np.ndarray":
        """
        Batch prediction returning raw probability arrays — required by
        LIME's LimeTextExplainer, which perturbs the input text hundreds
        of times and needs a `predict_fn(list_of_strings) -> np.ndarray`
        callable.

        Returns an (N, 2) numpy array of [P(NEGATIVE), P(POSITIVE)] per
        input text, matching self.id2label order.
        """
        import numpy as np

        inputs = self.tokenizer(
            texts, return_tensors="pt", truncation=True, max_length=512, padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

        return probs