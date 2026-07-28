"""
utils/explainability.py
=========================
Explainable AI module (SHAP + LIME).

Implements:
  1. SHAP for Text Sentiment  -> shap.Explainer (permutation algorithm) with
     a text masker over the DistilBERT SST-2 model, showing per-word SHAP
     values. Wrapped in full exception handling — SHAP failures degrade
     gracefully instead of crashing the app.
  2. SHAP for Facial Emotion  -> shap.Explainer (partition algorithm) with
     an Image masker over the Keras CNN, showing per-pixel-region SHAP
     contributions. Also wrapped in full exception handling.
  3. LIME for Text Sentiment  -> LimeTextExplainer. UNCHANGED.
  4. LIME for Facial Emotion  -> LimeImageExplainer. UNCHANGED.

UPDATED (chart sizing fix): both SHAP chart renderers now use
figsize=(6, 4) and are saved at dpi=120 with bbox_inches="tight" (per
the requested spec), producing a compact, consistently-sized PNG that
pairs with the fixed-aspect-ratio responsive CSS container in
components.css to eliminate the stretching/flickering previously seen
during rendering. SHAP computation logic itself is unchanged — only the
final chart's figure size/DPI changed.

NOTE ON SHAP + IMAGES / KERAS 3.x COMPATIBILITY:
SHAP's gradient-based image explainers (DeepExplainer / GradientExplainer)
require direct access to a model's internal computation graph / gradient
tape, using framework-specific hooks. Keras 3.x rewrote its internals to
be backend-agnostic (the same API can run on TensorFlow, JAX, or
PyTorch), which broke those assumptions — DeepExplainer/GradientExplainer
throw internal attribute/graph-access errors against a Keras 3 model.

THE FIX: use the model-agnostic shap.Explainer API with an Image masker
instead. This only requires a plain Python callable that takes a batch
of images and returns predictions — it treats the model as a black box
and never touches gradients or internal graph structure, so it works
identically regardless of TensorFlow/Keras version.

FIX ON TEXT SHAP (retained from prior patch):
shap.Explainer(...) without an explicit `algorithm` auto-selects
"partition" for text, which builds a hierarchical clustering tree over
tokens and throws on short inputs / certain tokenization edge cases.
Forcing algorithm="permutation" avoids clustering entirely, making it
robust for inputs of any length.

Both SHAP functions NEVER raise — any internal failure is caught,
logged with the full traceback for debugging, and a structured
"unavailable" response is returned so the rest of the application keeps
working normally.

Used by:
  - routes/explain_routes.py (Explainable AI page)
"""

import io
import base64
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, required for server-side rendering
import matplotlib.pyplot as plt

import shap
from lime.lime_text import LimeTextExplainer
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries

import config
from utils.text_sentiment import TextSentimentAnalyzer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazily-instantiated singletons (loading these repeatedly would be slow)
# ---------------------------------------------------------------------------
_text_model = None


def _get_text_model():
    global _text_model
    if _text_model is None:
        logger.info("Loading TextSentimentAnalyzer for explainability...")
        _text_model = TextSentimentAnalyzer()
    return _text_model


def _fig_to_base64(fig, dpi=120):
    """
    Convert a matplotlib figure to a base64-encoded PNG string.

    UPDATED: default dpi raised to 120 (per sizing spec) and
    bbox_inches="tight" is always applied so the exported PNG has no
    excess whitespace padding that could cause visual stretching inside
    the fixed-max-width CSS container.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


# =============================================================================
# 1. SHAP for Text Sentiment
# =============================================================================
def _render_shap_bar_chart(words, values, predicted_label, max_words=10):
    """
    Render a compact SHAP word-importance bar chart.

    UPDATED SIZING: figsize=(6, 4), dpi=120, bbox_inches="tight" (applied
    in _fig_to_base64), plt.tight_layout() before export. This produces a
    consistently-proportioned PNG that the CSS container in
    components.css displays at max-width:600px with auto height,
    preventing the stretching/flicker previously seen. Only the top
    `max_words` (by absolute SHAP value) are shown to keep the compact
    chart legible.
    """
    paired = list(zip(words, values))
    paired.sort(key=lambda wv: abs(wv[1]), reverse=True)
    paired = paired[:max_words]
    paired.sort(key=lambda wv: wv[1])

    display_words = [w for w, _ in paired]
    display_values = [v for _, v in paired]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors_list = ["#e74c3c" if v < 0 else "#2ecc71" for v in display_values]
    y_pos = np.arange(len(display_words))

    ax.barh(y_pos, display_values, color=colors_list)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_words, fontsize=8)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_xlabel(f"SHAP value (impact on '{predicted_label}')", fontsize=8)
    ax.set_title("SHAP Word Importance", fontsize=10, fontweight="bold")
    ax.set_facecolor("#1e1e2f")
    fig.patch.set_facecolor("#1e1e2f")
    ax.tick_params(colors="white", labelsize=8)
    ax.xaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#555")

    plt.tight_layout()

    return _fig_to_base64(fig, dpi=120)


def explain_text_sentiment_shap(text: str) -> dict:
    """
    Run SHAP's permutation-based text explainer on the DistilBERT SST-2
    model to compute per-word SHAP values for the predicted class.

    NEVER raises. Any failure (clustering errors, tokenization edge
    cases, unexpected exceptions) is caught, logged with the full
    traceback, and a structured "unavailable" response is returned.

    Returns (success case):
        {"success": True, "words": [...], "shap_values": [...],
         "predicted_label": str, "plot_base64": str}

    Returns (failure case):
        {"success": False, "message": "SHAP explanation is currently unavailable.",
         "words": [], "shap_values": [], "predicted_label": None, "plot_base64": None}
    """
    try:
        model = _get_text_model()

        def predict_fn(texts):
            return model.predict_proba_batch(list(texts))

        labels = list(model.id2label.values())  # e.g. ["NEGATIVE", "POSITIVE"]

        masker = shap.maskers.Text(tokenizer=r"\W+")

        # Forced permutation algorithm — avoids the hierarchical
        # clustering step that "partition" (SHAP's default for text)
        # performs, which is what was throwing on short/edge-case inputs.
        explainer = shap.Explainer(
            predict_fn,
            masker,
            output_names=labels,
            algorithm="permutation",
        )

        # Scale max_evals safely with input length rather than relying
        # purely on SHAP's "auto" default.
        approx_token_count = max(len(text.split()), 1)
        safe_max_evals = max(500, 2 * approx_token_count + 1)

        shap_values = explainer([text], max_evals=safe_max_evals)

        prediction = model.predict(text)
        predicted_label = prediction["sentiment"]
        class_idx = labels.index(predicted_label)

        words = list(shap_values.data[0])
        values = shap_values.values[0][:, class_idx]

        filtered = [(w, float(v)) for w, v in zip(words, values) if w.strip()]

        if not filtered:
            raise ValueError("SHAP produced no usable word-level values for this input.")

        words_clean = [w for w, _ in filtered]
        values_clean = [v for _, v in filtered]

        plot_base64 = _render_shap_bar_chart(words_clean, values_clean, predicted_label)

        return {
            "success": True,
            "words": words_clean,
            "shap_values": [round(v, 4) for v in values_clean],
            "predicted_label": predicted_label,
            "plot_base64": plot_base64,
        }

    except Exception as e:
        logger.error("SHAP text explanation failed: %s", e, exc_info=True)
        return {
            "success": False,
            "message": "SHAP explanation is currently unavailable.",
            "words": [],
            "shap_values": [],
            "predicted_label": None,
            "plot_base64": None,
        }


# =============================================================================
# 2. SHAP for Facial Emotion (model-agnostic, Keras-version-safe)
# =============================================================================
def _render_shap_image_chart(original_gray, shap_map, predicted_emotion):
    """
    Render a compact, side-by-side SHAP image explanation: the original
    face crop next to a heatmap of pixel-region SHAP contributions
    (red = pushed toward the prediction, blue = pushed away).

    UPDATED SIZING: figsize=(6, 4), dpi=120, bbox_inches="tight" (via
    _fig_to_base64), plt.tight_layout() before export — matches the
    text-SHAP chart's sizing spec so both SHAP visualizations behave
    identically inside the responsive CSS container.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6, 4))
    fig.patch.set_facecolor("#1e1e2f")

    axes[0].imshow(original_gray, cmap="gray")
    axes[0].set_title("Captured Face", color="white", fontsize=9)
    axes[0].axis("off")

    # Guard against an all-zero SHAP map (degenerate case) to avoid a
    # vmin == vmax == 0 error in imshow's color normalization.
    max_abs = float(np.max(np.abs(shap_map)))
    if max_abs == 0:
        max_abs = 1e-6

    im = axes[1].imshow(shap_map, cmap="bwr", vmin=-max_abs, vmax=max_abs)
    axes[1].set_title(f"SHAP: '{predicted_emotion}'", color="white", fontsize=9)
    axes[1].axis("off")

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6, colors="white")

    plt.tight_layout()

    return _fig_to_base64(fig, dpi=120)


def explain_face_emotion_shap(face_crop_gray_64x64, face_detector) -> dict:
    """
    Run a model-agnostic SHAP explanation on the facial emotion CNN
    using shap.Explainer + an Image masker (algorithm="partition").

    This deliberately avoids GradientExplainer/DeepExplainer (see the
    module-level docstring for why those are incompatible with Keras
    3.x) — instead it treats the model as a black box via
    face_detector.predict_from_face_crop, which works regardless of
    the underlying TensorFlow/Keras version.

    NEVER raises. Any failure is caught, logged with the full
    traceback, and a structured "unavailable" response is returned.

    Returns (success case):
        {"success": True, "predicted_emotion": str, "confidence": float,
         "plot_base64": str}

    Returns (failure case):
        {"success": False, "message": "SHAP explanation is currently unavailable.",
         "predicted_emotion": None, "confidence": None, "plot_base64": None}
    """
    try:
        labels = config.FER_EMOTION_LABELS

        image_shape = (config.FER_INPUT_SIZE[0], config.FER_INPUT_SIZE[1], 1)
        input_image = face_crop_gray_64x64.astype("float32").reshape(image_shape)

        def predict_fn(images):
            """
            SHAP calls this with a batch of perturbed images shaped
            (N, 64, 64, 1). predict_from_face_crop expects a single
            (64, 64) grayscale array, so loop over the batch.
            """
            batch_preds = []
            for img in images:
                gray = img.reshape(config.FER_INPUT_SIZE[0], config.FER_INPUT_SIZE[1])
                preds = face_detector.predict_from_face_crop(gray)
                batch_preds.append(preds)
            return np.array(batch_preds)

        # "blur" masking is SHAP's standard, well-tested default for
        # image partition explanations.
        masker = shap.maskers.Image("blur(8,8)", image_shape)

        explainer = shap.Explainer(
            predict_fn,
            masker,
            output_names=labels,
            algorithm="partition",
        )

        # Keep max_evals modest — this is a small 64x64 image, and a
        # live demo needs this to complete in a few seconds rather than
        # SHAP's much larger default meant for full-size photos.
        shap_values = explainer(
            np.expand_dims(input_image, axis=0),
            max_evals=300,
            batch_size=32,
        )

        original_preds = predict_fn(np.expand_dims(input_image, axis=0))[0]
        top_idx = int(np.argmax(original_preds))
        predicted_emotion = labels[top_idx]
        confidence = float(round(original_preds[top_idx], 4))

        # shap_values.values shape: (1, H, W, C, num_classes)
        class_shap_map = shap_values.values[0, :, :, 0, top_idx]

        plot_base64 = _render_shap_image_chart(
            face_crop_gray_64x64, class_shap_map, predicted_emotion
        )

        return {
            "success": True,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "plot_base64": plot_base64,
        }

    except Exception as e:
        logger.error("SHAP face explanation failed: %s", e, exc_info=True)
        return {
            "success": False,
            "message": "SHAP explanation is currently unavailable.",
            "predicted_emotion": None,
            "confidence": None,
            "plot_base64": None,
        }


# =============================================================================
# 3. LIME for Text Sentiment — UNCHANGED
# =============================================================================
def explain_text_sentiment_lime(text: str) -> dict:
    """
    Run LIME's text explainer on the DistilBERT SST-2 model, perturbing
    the input by removing words and observing prediction changes, to
    build a local linear approximation of word importance.

    Returns:
        {
            "words": [str, ...],
            "lime_weights": [float, ...],
            "predicted_label": str,
            "plot_base64": str
        }
    """
    model = _get_text_model()
    labels = list(model.id2label.values())

    def predict_fn(texts):
        return model.predict_proba_batch(list(texts))

    explainer = LimeTextExplainer(class_names=labels)

    prediction = model.predict(text)
    predicted_label = prediction["sentiment"]
    class_idx = labels.index(predicted_label)

    exp = explainer.explain_instance(
        text,
        predict_fn,
        num_features=config.LIME_NUM_FEATURES,
        num_samples=config.LIME_NUM_SAMPLES,
        labels=(class_idx,),
    )

    word_weight_pairs = exp.as_list(label=class_idx)
    words = [w for w, _ in word_weight_pairs]
    weights = [float(round(w, 4)) for _, w in word_weight_pairs]

    fig, ax = plt.subplots(figsize=(8, max(3, len(words) * 0.4)))
    colors = ["#e74c3c" if w < 0 else "#2ecc71" for w in weights]
    y_pos = np.arange(len(words))

    ax.barh(y_pos, weights, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_xlabel(f"LIME weight (local impact on '{predicted_label}' prediction)")
    ax.set_title("LIME Local Explanation — Text Sentiment", fontsize=12, fontweight="bold")
    ax.set_facecolor("#1e1e2f")
    fig.patch.set_facecolor("#1e1e2f")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#555")

    plot_base64 = _fig_to_base64(fig, dpi=110)

    return {
        "words": words,
        "lime_weights": weights,
        "predicted_label": predicted_label,
        "plot_base64": plot_base64,
    }


# =============================================================================
# 4. LIME for Facial Emotion (image regions) — UNCHANGED
# =============================================================================
def explain_face_emotion_lime(face_crop_gray_64x64, face_detector) -> dict:
    """
    Run LIME's image explainer on the last captured face crop from the
    FER model, highlighting which superpixel regions (e.g. eyes, mouth,
    brow) most influenced the predicted emotion.

    Args:
        face_crop_gray_64x64: grayscale np.array, shape (64, 64), as
            cached by FaceEmotionDetector.last_face_crop
        face_detector: the FaceEmotionDetector instance (used to call
            predict_from_face_crop for LIME's perturbation loop)

    Returns:
        {
            "predicted_emotion": str,
            "confidence": float,
            "plot_base64": str
        }
    """
    labels = config.FER_EMOTION_LABELS

    rgb_face = np.stack([face_crop_gray_64x64] * 3, axis=-1).astype("uint8")

    def predict_fn(images_rgb):
        batch_preds = []
        for img_rgb in images_rgb:
            gray = img_rgb[:, :, 0]
            preds = face_detector.predict_from_face_crop(gray)
            batch_preds.append(preds)
        return np.array(batch_preds)

    explainer = LimeImageExplainer()

    explanation = explainer.explain_instance(
        rgb_face,
        predict_fn,
        top_labels=1,
        hide_color=0,
        num_samples=config.LIME_NUM_SAMPLES,
    )

    original_preds = predict_fn(np.expand_dims(rgb_face, axis=0))[0]
    top_idx = int(np.argmax(original_preds))
    predicted_emotion = labels[top_idx]
    confidence = float(round(original_preds[top_idx], 4))

    temp, mask = explanation.get_image_and_mask(
        label=top_idx,
        positive_only=True,
        num_features=6,
        hide_rest=False,
    )
    boundary_img = mark_boundaries(temp / 255.0, mask)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    fig.patch.set_facecolor("#1e1e2f")

    axes[0].imshow(face_crop_gray_64x64, cmap="gray")
    axes[0].set_title("Captured Face", color="white", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(boundary_img)
    axes[1].set_title(f"LIME: Regions -> '{predicted_emotion}'", color="white", fontsize=11)
    axes[1].axis("off")

    plot_base64 = _fig_to_base64(fig, dpi=110)

    return {
        "predicted_emotion": predicted_emotion,
        "confidence": confidence,
        "plot_base64": plot_base64,
    }