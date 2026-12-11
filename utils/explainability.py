"""
utils/explainability.py
=========================
Explainable AI (SHAP + LIME) for the three model-based modalities.

  Modality | Model explained                        | Features
  ---------|----------------------------------------|------------------------------
  Text     | DistilBERT SST-2 (predict_proba_batch) | words / tokens
  Face     | mini_XCEPTION FER2013 (batched predict)| image regions (SHAP: blur
           |                                        | partition, LIME: SLIC superpixels)
  Speech   | Wav2Vec2 A/D/V regression -> emotion   | time segments of the clip
           | probability (same mapping as the app)  | (masked to silence)

Every explanation is computed from the real model's predictions on
perturbed copies of the user's real input. Nothing is synthesised: if an
explanation cannot be computed, the function returns
{"success": False, "message": <reason>} instead of a placeholder chart.

Problems fixed in this version
------------------------------
* Text SHAP failed on EVERY input: shap.Explainer() probes whether the model
  is a transformers model, which makes transformers import its TensorFlow
  classes; with TensorFlow 2.16 (Keras 3) transformers 4.42 raises. config.py
  now sets USE_TF=0 (this app only uses the PyTorch transformers models).
* Text SHAP crashed on one-word inputs (SHAP's Text masker builds a
  clustering tree even for the permutation algorithm; with one token the
  tree is empty). One token is now solved exactly: phi = f(x) - f(masked).
* Text SHAP's evaluation budget was based on whitespace words, not SHAP's
  regex tokens, so punctuation-heavy text could fall below 2*M+1 evals.
* Face SHAP/LIME called Keras predict() once per perturbed image (~60 ms
  each, 30+ s per explanation). They now use one batched predict call.
* Face LIME used LIME's default quickshift segmentation, which splits a
  64x64 face into only ~3 superpixels (meaningless). It now uses SLIC
  superpixels (~35-40 regions) and mean-colour hiding.
* LIME results now include the explained class probability, the surrogate
  model's local fit (R^2) and signed region/word weights.
"""

import io
import os
import base64
import logging

# Must be set before transformers is imported (see module docstring).
os.environ.setdefault("USE_TF", "0")

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server-side rendering
import matplotlib.pyplot as plt

import shap
from lime.lime_text import LimeTextExplainer
from lime.lime_image import LimeImageExplainer
from lime.lime_base import LimeBase
from skimage.segmentation import slic

import config

logger = logging.getLogger(__name__)

# Compact, consistent chart styling (charts are shown inside dashboard cards)
_BG = "#1e1e2f"
_POS = "#2ecc71"
_NEG = "#e74c3c"
_DPI = 110


class ExplanationError(Exception):
    """An explanation could not be computed; the message is user-facing."""


def _fail(message, **extra):
    out = {"success": False, "message": message}
    out.update(extra)
    return out


def _fig_to_base64(fig, dpi=_DPI):
    """Encode a matplotlib figure as a PNG data URL and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")


def _style_axes(ax, title):
    ax.set_facecolor(_BG)
    ax.set_title(title, fontsize=9, fontweight="bold", color="white")
    ax.tick_params(colors="white", labelsize=7)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#555")


def _bar_chart(labels, values, title, xlabel, max_items=10):
    """Horizontal signed bar chart, strongest |value| at the top."""
    pairs = sorted(zip(labels, values), key=lambda p: abs(p[1]), reverse=True)[:max_items]
    pairs.reverse()  # barh draws bottom-up
    height = 0.9 + 0.28 * max(len(pairs), 1)
    fig, ax = plt.subplots(figsize=(5.2, min(height, 3.8)))
    fig.patch.set_facecolor(_BG)
    y = np.arange(len(pairs))
    ax.barh(y, [v for _, v in pairs], color=[_NEG if v < 0 else _POS for _, v in pairs])
    ax.set_yticks(y)
    ax.set_yticklabels([str(l) for l, _ in pairs], fontsize=7)
    ax.axvline(0, color="#888", linewidth=0.8)
    ax.set_xlabel(xlabel, fontsize=7)
    _style_axes(ax, title)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _sig(v, digits=4):
    """Round to significant digits (not decimal places) so small but real
    attributions are not displayed as 0."""
    v = float(v)
    return 0.0 if v == 0 or not np.isfinite(v) else float(f"{v:.{digits}g}")


def _top_features(labels, values, n=5):
    pairs = sorted(zip(labels, values), key=lambda p: abs(p[1]), reverse=True)[:n]
    return [{"feature": str(l), "value": _sig(v)} for l, v in pairs]


def _get_text_model():
    """Reuse the same DistilBERT instance as the Text Sentiment page."""
    from utils import model_registry
    return model_registry.get_text_model()


def _run_safely(name, fn, *args, **kwargs):
    """Run an explainer; convert any failure into a structured error dict."""
    try:
        return fn(*args, **kwargs)
    except ExplanationError as e:
        logger.warning("%s explanation not possible: %s", name, e)
        return _fail(str(e))
    except Exception as e:
        logger.error("%s explanation failed: %s", name, e, exc_info=True)
        return _fail(f"{name} explanation failed: {type(e).__name__}: {e}")


# =============================================================================
# TEXT
# =============================================================================
def _text_setup(text):
    text = (text or "").strip()
    if not text:
        raise ExplanationError("No text to explain.")
    model = _get_text_model()
    labels = [model.id2label[i] for i in sorted(model.id2label)]

    def predict_fn(texts):
        texts = [str(t) for t in texts]
        return np.asarray(model.predict_proba_batch(texts), dtype=float)

    probs = predict_fn([text])[0]
    class_idx = int(np.argmax(probs))
    return text, labels, predict_fn, probs, class_idx


def _explain_text_shap(text):
    text, labels, predict_fn, probs, class_idx = _text_setup(text)
    masker = shap.maskers.Text(tokenizer=r"\W+")
    n_tokens = int(masker.shape(text)[1])
    if n_tokens == 0:
        raise ExplanationError("The text contains no words to explain.")

    if n_tokens == 1:
        # Exact Shapley value for a single feature: f(x) - f(fully masked).
        masked = masker(np.zeros(1, dtype=bool), text)[0]
        base = predict_fn(list(masked))[0]
        tokens = [text]
        values = np.array([probs[class_idx] - base[class_idx]])
        base_value = float(base[class_idx])
    else:
        explainer = shap.Explainer(predict_fn, masker, output_names=labels, algorithm="permutation")
        # Permutation SHAP needs >= 2*M+1 evaluations; use several permutations.
        max_evals = max(2 * n_tokens + 1, min(10 * (2 * n_tokens + 1), 2000))
        sv = explainer([text], max_evals=max_evals, silent=True)
        tokens = [str(t) for t in sv.data[0]]
        values = np.asarray(sv.values[0])[:, class_idx]
        base_value = float(np.asarray(sv.base_values[0])[class_idx])

    pairs = [(t.strip(), float(v)) for t, v in zip(tokens, values) if t.strip()]
    if not pairs:
        raise ExplanationError("SHAP produced no word-level values for this input.")
    words = [w for w, _ in pairs]
    vals = [v for _, v in pairs]
    label = labels[class_idx]
    return {
        "success": True,
        "method": "shap",
        "modality": "text",
        "predicted_label": label,
        "probability": round(float(probs[class_idx]), 4),
        "base_value": round(base_value, 4),
        "words": words,
        "shap_values": [_sig(v) for v in vals],
        "top_features": _top_features(words, vals),
        "plot_base64": _bar_chart(words, vals, f"SHAP word impact on '{label}'",
                                  "SHAP value (change in probability)"),
    }


def explain_text_sentiment_shap(text: str) -> dict:
    """Per-word SHAP values for the predicted DistilBERT class. Never raises."""
    return _run_safely("SHAP text", _explain_text_shap, text)


def _explain_text_lime(text):
    text, labels, predict_fn, probs, class_idx = _text_setup(text)
    explainer = LimeTextExplainer(class_names=labels)
    exp = explainer.explain_instance(
        text, predict_fn, labels=(class_idx,),
        num_features=config.LIME_NUM_FEATURES, num_samples=config.LIME_NUM_SAMPLES,
    )
    pairs = exp.as_list(label=class_idx)
    if not pairs:
        raise ExplanationError("LIME produced no word weights for this input.")
    words = [w for w, _ in pairs]
    weights = [float(w) for _, w in pairs]
    label = labels[class_idx]
    return {
        "success": True,
        "method": "lime",
        "modality": "text",
        "predicted_label": label,
        "probability": round(float(probs[class_idx]), 4),
        "local_fit_r2": round(float(exp.score), 4),
        "words": words,
        "lime_weights": [_sig(w) for w in weights],
        "top_features": _top_features(words, weights),
        "plot_base64": _bar_chart(words, weights, f"LIME word weights for '{label}'",
                                  "Local surrogate weight"),
    }


def explain_text_sentiment_lime(text: str) -> dict:
    """LIME word weights for the predicted DistilBERT class. Never raises."""
    return _run_safely("LIME text", _explain_text_lime, text)


# =============================================================================
# FACE
# =============================================================================
def _face_setup(face_crop, face_detector):
    if face_crop is None:
        raise ExplanationError("No captured face to explain. Run Live Webcam Analysis first.")
    crop = np.asarray(face_crop)
    h, w = config.FER_INPUT_SIZE[1], config.FER_INPUT_SIZE[0]
    if crop.ndim == 3 and crop.shape[-1] == 1:
        crop = crop[..., 0]
    if crop.shape != (h, w):
        raise ExplanationError(f"Face crop has shape {crop.shape}, expected {(h, w)}.")
    crop = crop.astype("float32")

    def predict_fn(images):
        imgs = np.asarray(images, dtype="float32")
        if imgs.ndim == 4 and imgs.shape[-1] == 3:  # LIME passes RGB copies
            imgs = imgs.mean(axis=-1)
        return face_detector.predict_batch_from_face_crops(imgs)

    probs = predict_fn(crop[np.newaxis])[0]
    class_idx = int(np.argmax(probs))
    return crop, predict_fn, probs, class_idx


def _face_figure(crop, overlay, title, cmap=None, vlim=None):
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.6))
    fig.patch.set_facecolor(_BG)
    axes[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Captured face", color="white", fontsize=8)
    axes[0].axis("off")
    if cmap:
        axes[1].imshow(crop, cmap="gray", vmin=0, vmax=255)
        im = axes[1].imshow(overlay, cmap=cmap, vmin=-vlim, vmax=vlim, alpha=0.6)
        cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6, colors="white")
    else:
        axes[1].imshow(overlay)
    axes[1].set_title(title, color="white", fontsize=8)
    axes[1].axis("off")
    fig.tight_layout()
    return _fig_to_base64(fig)


def _explain_face_shap(face_crop, face_detector):
    crop, predict_fn, probs, class_idx = _face_setup(face_crop, face_detector)
    labels = config.FER_EMOTION_LABELS
    shape = crop.shape + (1,)
    masker = shap.maskers.Image("blur(8,8)", shape)
    explainer = shap.Explainer(predict_fn, masker, output_names=labels, algorithm="partition")
    sv = explainer(crop.reshape((1,) + shape), max_evals=1000, batch_size=128,
                   outputs=[class_idx], silent=True)
    values = np.asarray(sv.values)
    # (1, H, W, 1, n_outputs) -> (H, W)
    shap_map = values.reshape(values.shape[0], shape[0], shape[1], -1)[0, :, :, 0]
    max_abs = float(np.max(np.abs(shap_map)))
    if not np.isfinite(max_abs) or max_abs == 0:
        raise ExplanationError("SHAP values were all zero for this face; no region influenced the prediction.")
    emotion = labels[class_idx]

    # Region summary (3x3 grid: upper/middle/lower x left/centre/right)
    regions = {}
    rows = np.array_split(np.arange(shape[0]), 3)
    cols = np.array_split(np.arange(shape[1]), 3)
    names_r, names_c = ["upper", "middle", "lower"], ["left", "centre", "right"]
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            regions[f"{names_r[i]}-{names_c[j]}"] = float(shap_map[np.ix_(r, c)].sum())

    return {
        "success": True,
        "method": "shap",
        "modality": "face",
        "predicted_emotion": emotion,
        "confidence": round(float(probs[class_idx]), 4),
        "base_value": round(float(np.asarray(sv.base_values).reshape(-1)[0]), 4),
        "shap_sum": round(float(shap_map.sum()), 4),
        "top_features": _top_features(list(regions), list(regions.values())),
        "plot_base64": _face_figure(crop, shap_map, f"SHAP for '{emotion}' (red = supports)",
                                    cmap="bwr", vlim=max_abs),
    }


def explain_face_emotion_shap(face_crop_gray_64x64, face_detector) -> dict:
    """Pixel-region SHAP for the predicted facial emotion. Never raises."""
    return _run_safely("SHAP face", _explain_face_shap, face_crop_gray_64x64, face_detector)


def _face_segments(image_rgb):
    gray = image_rgb[..., 0].astype(float) / 255.0
    return slic(gray, n_segments=50, compactness=0.1, channel_axis=None, start_label=0)


def _explain_face_lime(face_crop, face_detector):
    crop, predict_fn, probs, class_idx = _face_setup(face_crop, face_detector)
    labels = config.FER_EMOTION_LABELS
    rgb = np.stack([crop] * 3, axis=-1).astype("float64")
    explainer = LimeImageExplainer(random_state=0)
    exp = explainer.explain_instance(
        rgb, predict_fn, labels=(class_idx,), top_labels=None, hide_color=None,
        num_samples=config.LIME_NUM_SAMPLES, batch_size=128,
        segmentation_fn=_face_segments, random_seed=0,
    )
    n_segments = int(len(np.unique(exp.segments)))
    weights = dict(exp.local_exp[class_idx])
    if not weights:
        raise ExplanationError("LIME produced no region weights for this face.")

    # Colour superpixels by signed weight: green supports, red opposes.
    seg = exp.segments
    max_w = max(abs(w) for w in weights.values()) or 1e-9
    heat = np.zeros(seg.shape, dtype=float)
    for s_id, w in weights.items():
        heat[seg == s_id] = w
    emotion = labels[class_idx]
    top = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    plot = _face_figure(crop, heat, f"LIME regions for '{emotion}'", cmap="RdYlGn", vlim=max_w)
    # Region centroids give a human-readable location for the top superpixels
    top_features = []
    for s_id, w in top:
        ys, xs = np.nonzero(seg == s_id)
        vert = ["upper", "middle", "lower"][min(int(ys.mean() / seg.shape[0] * 3), 2)]
        horiz = ["left", "centre", "right"][min(int(xs.mean() / seg.shape[1] * 3), 2)]
        top_features.append({"feature": f"region {s_id} ({vert}-{horiz})", "value": _sig(w)})

    return {
        "success": True,
        "method": "lime",
        "modality": "face",
        "predicted_emotion": emotion,
        "confidence": round(float(probs[class_idx]), 4),
        "local_fit_r2": round(float(exp.score[class_idx] if isinstance(exp.score, dict) else exp.score), 4),
        "num_superpixels": n_segments,
        "top_features": top_features,
        "plot_base64": plot,
    }


def explain_face_emotion_lime(face_crop_gray_64x64, face_detector) -> dict:
    """LIME superpixel explanation for the predicted facial emotion. Never raises."""
    return _run_safely("LIME face", _explain_face_lime, face_crop_gray_64x64, face_detector)


# =============================================================================
# SPEECH (time-segment attribution)
# =============================================================================
SPEECH_MAX_SEGMENTS = 10
SPEECH_MIN_SEGMENT_SEC = 0.4
SPEECH_MAX_SECONDS = 20.0
SPEECH_LIME_SAMPLES = 60


def _speech_setup(wav_path, ser_model):
    if not wav_path or not os.path.exists(wav_path):
        raise ExplanationError("No recorded audio to explain. Run Speech analysis first.")
    import librosa
    from utils.speech_emotion import dimensions_to_distribution

    signal, _ = librosa.load(wav_path, sr=ser_model.target_sr, mono=True)
    sr = ser_model.target_sr
    if len(signal) < 0.5 * sr:
        raise ExplanationError("Audio is too short to explain (need at least 0.5 s).")
    if len(signal) > SPEECH_MAX_SECONDS * sr:
        signal = signal[: int(SPEECH_MAX_SECONDS * sr)]
    duration = len(signal) / sr
    n_seg = int(np.clip(round(duration / SPEECH_MIN_SEGMENT_SEC), 2, SPEECH_MAX_SEGMENTS))
    bounds = np.linspace(0, len(signal), n_seg + 1).astype(int)

    labels = list(config.UNIFIED_EMOTIONS)

    def masked_signals(masks):
        out = []
        for m in masks:
            s = signal.copy()
            for k, keep in enumerate(m):
                if not keep:
                    s[bounds[k]:bounds[k + 1]] = 0.0
            out.append(s)
        return out

    def predict_fn(masks):
        """Binary segment masks -> unified-emotion probabilities (N, 7)."""
        masks = np.asarray(masks)
        dims = ser_model.predict_dimensions_batch(masked_signals(masks))
        rows = []
        for a, d, v in np.clip(dims, 0.0, 1.0):
            dist, _ = dimensions_to_distribution(a, d, v)
            rows.append([dist[e] for e in labels])
        return np.asarray(rows, dtype=float)

    probs = predict_fn(np.ones((1, n_seg)))[0]
    class_idx = int(np.argmax(probs))
    seg_labels = [f"{bounds[k] / sr:.1f}-{bounds[k + 1] / sr:.1f}s" for k in range(n_seg)]
    return signal, sr, bounds, labels, predict_fn, probs, class_idx, seg_labels


def _speech_figure(signal, sr, bounds, values, title, value_label):
    """
    Two-panel speech explanation:
      top    - waveform with each time segment shaded by its contribution
      bottom - one bar per segment with the signed value (support / oppose)
    """
    values = np.asarray(values, dtype=float)
    fig, (ax_w, ax_b) = plt.subplots(2, 1, figsize=(5.6, 3.6), sharex=True,
                                     gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.12})
    fig.patch.set_facecolor(_BG)
    t = np.arange(len(signal)) / sr
    step = max(1, len(signal) // 4000)
    max_v = max(float(np.max(np.abs(values))), 1e-12)
    for k, v in enumerate(values):
        ax_w.axvspan(bounds[k] / sr, bounds[k + 1] / sr, color=_POS if v >= 0 else _NEG,
                     alpha=0.1 + 0.6 * abs(v) / max_v, linewidth=0)
        ax_w.axvline(bounds[k] / sr, color="#777", linewidth=0.4)
    ax_w.plot(t[::step], signal[::step], color="#e5e7eb", linewidth=0.45, alpha=0.6)
    ax_w.set_yticks([])
    _style_axes(ax_w, title)

    centers = [(bounds[k] + bounds[k + 1]) / 2 / sr for k in range(len(values))]
    widths = [(bounds[k + 1] - bounds[k]) / sr * 0.85 for k in range(len(values))]
    ax_b.bar(centers, values, width=widths, color=[_POS if v >= 0 else _NEG for v in values])
    ax_b.axhline(0, color="#888", linewidth=0.6)
    ax_b.set_ylabel(value_label, fontsize=7)
    ax_b.set_xlabel("time (s)", fontsize=7)
    ax_b.set_xlim(0, len(signal) / sr)
    _style_axes(ax_b, "")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.9, bottom=0.13)
    return _fig_to_base64(fig)


def _explain_speech_shap(wav_path, ser_model):
    signal, sr, bounds, labels, predict_fn, probs, class_idx, seg_labels = _speech_setup(wav_path, ser_model)
    n = len(seg_labels)
    background = np.zeros((1, n))
    explainer = shap.Explainer(predict_fn, shap.maskers.Independent(background, max_samples=1),
                               output_names=labels, algorithm="permutation")
    sv = explainer(np.ones((1, n)), max_evals=2 * (2 * n + 1), silent=True)
    values = np.asarray(sv.values[0])[:, class_idx]
    emotion = labels[class_idx]
    return {
        "success": True,
        "method": "shap",
        "modality": "speech",
        "predicted_emotion": emotion,
        "confidence": round(float(probs[class_idx]), 4),
        "base_value": round(float(np.asarray(sv.base_values[0])[class_idx]), 4),
        "segments": seg_labels,
        "shap_values": [_sig(v) for v in values],
        "top_features": _top_features(seg_labels, values),
        "base_value_label": "SHAP baseline (all segments silenced)",
        "duration_sec": round(len(signal) / sr, 2),
        "plot_base64": _speech_figure(signal, sr, bounds, values, f"SHAP: time segments vs '{emotion}'",
                                      "SHAP value"),
    }


def explain_speech_emotion_shap(wav_path, ser_model) -> dict:
    """SHAP over time segments for the predicted speech emotion. Never raises."""
    return _run_safely("SHAP speech", _explain_speech_shap, wav_path, ser_model)


def _explain_speech_lime(wav_path, ser_model, num_samples=SPEECH_LIME_SAMPLES):
    signal, sr, bounds, labels, predict_fn, probs, class_idx, seg_labels = _speech_setup(wav_path, ser_model)
    n = len(seg_labels)
    rng = np.random.RandomState(0)
    data = rng.randint(0, 2, size=(num_samples, n))
    data[0, :] = 1  # first row is the unmodified clip, as in lime_image
    preds = predict_fn(data)
    # Cosine distance to the original (all-ones) mask, as LIME does for images
    norms = np.linalg.norm(data, axis=1)
    cos = np.where(norms > 0, data.sum(axis=1) / (norms * np.sqrt(n) + 1e-12), 0.0)
    distances = 1.0 - cos
    kernel_width = 0.25

    def kernel(d):
        return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))

    base = LimeBase(kernel, random_state=0)
    _, exp_list, score, _ = base.explain_instance_with_data(
        data, preds, distances, class_idx, num_features=n)
    weights = np.zeros(n)
    for k, w in exp_list:
        weights[int(k)] = w
    emotion = labels[class_idx]
    return {
        "success": True,
        "method": "lime",
        "modality": "speech",
        "predicted_emotion": emotion,
        "confidence": round(float(probs[class_idx]), 4),
        "local_fit_r2": round(float(score), 4),
        "segments": seg_labels,
        "lime_weights": [_sig(w) for w in weights],
        "top_features": _top_features(seg_labels, weights),
        "duration_sec": round(len(signal) / sr, 2),
        "plot_base64": _speech_figure(signal, sr, bounds, weights, f"LIME: time segments vs '{emotion}'",
                                      "LIME weight"),
    }


def explain_speech_emotion_lime(wav_path, ser_model) -> dict:
    """LIME over time segments for the predicted speech emotion. Never raises."""
    return _run_safely("LIME speech", _explain_speech_lime, wav_path, ser_model)
