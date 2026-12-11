"""
utils/report_generator.py
===========================
AI Emotion Analysis Report Generator.

Builds a multi-page, professionally formatted PDF report summarizing the
current session's multimodal sentiment analysis results: a cover page,
a user analysis table, confidence/distribution charts, a captured face
screenshot, SHAP/LIME explainability summaries, a human-readable
conclusion, an emotion-based recommendation, model attribution, and a
QR code linking back to the application.

Design notes:
  - All chart/image assets are built in-memory (io.BytesIO) and embedded
    via reportlab.lib.utils.ImageReader — no temporary image files are
    written to disk, only the final PDF.
  - Uses reportlab's base-14 Helvetica fonts (no external font files
    needed — guarantees this runs identically on any Windows machine).
  - Every section degrades gracefully to "Not Available" / a placeholder
    box instead of crashing when a modality wasn't analyzed this session.
"""

import os
import io
import uuid
import logging
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qrcode
from PIL import Image as PILImage

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Table, TableStyle
from reportlab.pdfgen import canvas

import config

logger = logging.getLogger(__name__)

PAGE_WIDTH, PAGE_HEIGHT = A4
TOTAL_PAGES = 5

# ---------------------------------------------------------------------------
# Color palette (print-friendly — white background, saturated accents)
# ---------------------------------------------------------------------------
BRAND_PRIMARY = colors.HexColor("#4338CA")
BRAND_SECONDARY = colors.HexColor("#0EA5E9")
TEXT_DARK = colors.HexColor("#111827")
TEXT_MUTED = colors.HexColor("#6B7280")
BORDER_LIGHT = colors.HexColor("#E5E7EB")

EMOTION_COLORS_HEX = {
    "happy": "#22C55E",
    "sad": "#3B82F6",
    "angry": "#EF4444",
    "fear": "#A855F7",
    "surprise": "#F59E0B",
    "disgust": "#14B8A6",
    "neutral": "#9CA3AF",
}

EMOTION_EMOJI = {
    "happy": "😄", "sad": "😢", "angry": "😠", "fear": "😨",
    "surprise": "😲", "disgust": "🤢", "neutral": "😐",
}

RECOMMENDATIONS = {
    "happy": "Keep maintaining positive engagement. Continue activities that "
             "sustain this positive emotional state.",
    "sad": "Consider taking a short break and talking with friends or family. "
           "If low mood persists, speaking with a professional can help.",
    "angry": "Take a short pause before making important decisions. Deep "
             "breathing or stepping away briefly can help regulate the response.",
    "fear": "Consider grounding techniques (slow breathing, naming what you "
            "observe) to ease tension before continuing.",
    "surprise": "Take a moment to process the unexpected information before "
                "reacting or deciding next steps.",
    "disgust": "Identify the specific trigger and consider whether the "
               "situation needs to be addressed or avoided going forward.",
    "neutral": "No significant emotional concern detected. Engagement "
               "levels appear stable.",
}

MODELS_USED = [
    "TensorFlow / Keras — Facial Emotion Recognition (mini_XCEPTION)",
    "OpenCV — Face Detection (Haar Cascade)",
    "MediaPipe — Behavioral Analysis (Face Mesh)",
    "Wav2Vec2 (audeering) — Speech Emotion Recognition",
    "DistilBERT (SST-2) — Text Sentiment Analysis",
    "SHAP — Explainable AI (text)",
    "LIME — Explainable AI (text + image)",
]


# =============================================================================
# Small formatting helpers
# =============================================================================
def _fmt_pct(value):
    if value is None:
        return "Not Available"
    try:
        return f"{round(float(value) * 100, 1)}%"
    except (TypeError, ValueError):
        return "Not Available"


def _emotion_color(emotion):
    if not emotion:
        return colors.HexColor(EMOTION_COLORS_HEX["neutral"])
    return colors.HexColor(EMOTION_COLORS_HEX.get(emotion.lower(), EMOTION_COLORS_HEX["neutral"]))


def _safe(value, fallback="Not Available"):
    if value is None:
        return fallback
    if isinstance(value, str) and value.strip() == "":
        return fallback
    return value


# =============================================================================
# Chart builders (matplotlib -> in-memory PNG -> ImageReader)
# =============================================================================
def _build_bar_chart(probabilities: dict) -> ImageReader:
    """Horizontal bar chart of emotion probabilities, print-friendly (white bg)."""
    labels = list(probabilities.keys())
    values = [round(v * 100, 1) for v in probabilities.values()]
    bar_colors = [EMOTION_COLORS_HEX.get(l.lower(), "#9CA3AF") for l in labels]

    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=bar_colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([l.capitalize() for l in labels], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", fontsize=9)
    ax.set_title("Emotion Confidence Distribution", fontsize=12, fontweight="bold", color="#111827")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    for i, v in enumerate(values):
        ax.text(v + 1.5, i, f"{v}%", va="center", fontsize=8, color="#374151")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return ImageReader(buf)


def _build_pie_chart(distribution: dict) -> ImageReader:
    """Pie chart of emotion distribution (counts or proportions)."""
    labels = list(distribution.keys())
    values = list(distribution.values())
    pie_colors = [EMOTION_COLORS_HEX.get(l.lower(), "#9CA3AF") for l in labels]

    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    fig.patch.set_facecolor("white")

    ax.pie(
        values,
        labels=[l.capitalize() for l in labels],
        colors=pie_colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 9, "color": "#111827"},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Emotion Distribution", fontsize=12, fontweight="bold", color="#111827")
    ax.axis("equal")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return ImageReader(buf)


def _build_confidence_meter(confidence: float, emotion: str) -> ImageReader:
    """A simple horizontal 'gauge' bar showing overall confidence 0-100%."""
    pct = round((confidence or 0) * 100, 1)
    color_hex = EMOTION_COLORS_HEX.get((emotion or "neutral").lower(), "#9CA3AF")

    fig, ax = plt.subplots(figsize=(6.2, 1.1), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F3F4F6")

    ax.barh([0], [100], color="#E5E7EB", height=0.6)
    ax.barh([0], [pct], color=color_hex, height=0.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    ha = "left" if pct < 90 else "right"
    ax.text(pct, 0, f" {pct}%", va="center", ha=ha, fontsize=11, fontweight="bold", color="#111827")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Overall Confidence Meter", fontsize=11, fontweight="bold", color="#111827", loc="left")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return ImageReader(buf)


def _build_qr_code(url: str) -> ImageReader:
    """Generate a QR code linking to the application homepage."""
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def _build_face_screenshot(face_crop_array):
    """Convert a cached grayscale 64x64 face crop (numpy array) into a PNG image."""
    if face_crop_array is None:
        return None
    img = PILImage.fromarray(face_crop_array.astype("uint8")).convert("L").resize((256, 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


# =============================================================================
# Footer / Section heading helpers
# =============================================================================
def _draw_footer(c: canvas.Canvas, page_num: int, session_id: str):
    c.setStrokeColor(BORDER_LIGHT)
    c.setLineWidth(0.5)
    c.line(2 * cm, 1.6 * cm, PAGE_WIDTH - 2 * cm, 1.6 * cm)

    c.setFont("Helvetica", 8)
    c.setFillColor(TEXT_MUTED)
    c.drawString(2 * cm, 1.15 * cm, f"Session ID: {session_id}")
    c.drawCentredString(PAGE_WIDTH / 2, 1.15 * cm, "Generated by AI — Multimodal Sentiment Analysis System")
    c.drawRightString(PAGE_WIDTH - 2 * cm, 1.15 * cm, f"Page {page_num} of {TOTAL_PAGES}")


def _draw_section_heading(c: canvas.Canvas, text: str, y: float):
    c.setFillColor(BRAND_PRIMARY)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(2 * cm, y, text)
    c.setStrokeColor(BRAND_PRIMARY)
    c.setLineWidth(1.5)
    c.line(2 * cm, y - 0.25 * cm, PAGE_WIDTH - 2 * cm, y - 0.25 * cm)


def _draw_placeholder_box(c, x, y, w, h, message):
    c.setStrokeColor(BORDER_LIGHT)
    c.setFillColor(colors.HexColor("#F9FAFB"))
    c.roundRect(x, y, w, h, 6, fill=1, stroke=1)
    c.setFillColor(TEXT_MUTED)
    c.setFont("Helvetica-Oblique", 9)
    c.drawCentredString(x + w / 2, y + h / 2, message)


def _draw_logo_placeholder(c, x, y, size, label):
    c.setStrokeColor(colors.white)
    c.setFillColor(colors.HexColor("#6366F1"))
    c.roundRect(x, y, size, size, 4, fill=1, stroke=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica", 6)
    c.drawCentredString(x + size / 2, y + size / 2 - 3, label)


def _draw_wrapped_text(c, text, x, y, max_width, font_size, font="Helvetica", leading=None):
    """Simple word-wrap for canvas.drawString, returns the new y position."""
    leading = leading or (font_size + 2)
    words = text.split()
    line = ""
    c.setFont(font, font_size)
    for word in words:
        test_line = f"{line} {word}".strip()
        if c.stringWidth(test_line, font, font_size) <= max_width:
            line = test_line
        else:
            c.drawString(x, y, line)
            y -= leading
            line = word
    if line:
        c.drawString(x, y, line)
        y -= leading
    return y


# =============================================================================
# Page builders
# =============================================================================
def _draw_cover_page(c: canvas.Canvas, session_id: str, generated_at: datetime):
    c.setFillColor(BRAND_PRIMARY)
    c.rect(0, PAGE_HEIGHT - 3 * cm, PAGE_WIDTH, 3 * cm, fill=1, stroke=0)

    logo_path = os.path.join(config.STATIC_DIR, "images", "logo.png")
    logo_size = 2.1 * cm
    if os.path.exists(logo_path):
        try:
            c.drawImage(logo_path, 2 * cm, PAGE_HEIGHT - 2.6 * cm, width=logo_size,
                        height=logo_size, preserveAspectRatio=True, mask="auto")
        except Exception:
            _draw_logo_placeholder(c, 2 * cm, PAGE_HEIGHT - 2.6 * cm, logo_size, "Project Logo")
    else:
        _draw_logo_placeholder(c, 2 * cm, PAGE_HEIGHT - 2.6 * cm, logo_size, "Project Logo")

    _draw_logo_placeholder(c, PAGE_WIDTH - 2 * cm - logo_size, PAGE_HEIGHT - 2.6 * cm,
                            logo_size, "University Logo")

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(PAGE_WIDTH / 2, PAGE_HEIGHT - 1.7 * cm, "AI EMOTION ANALYSIS REPORT")

    c.setFillColor(TEXT_DARK)
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(PAGE_WIDTH / 2, PAGE_HEIGHT - 6.5 * cm,
                        "Real-Time Multimodal Sentiment Analysis")
    c.drawCentredString(PAGE_WIDTH / 2, PAGE_HEIGHT - 7.4 * cm, "and Emotion Recognition System")

    c.setFillColor(BRAND_SECONDARY)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(PAGE_WIDTH / 2, PAGE_HEIGHT - 8.6 * cm, "AI Generated Emotion Analysis Report")

    box_y = PAGE_HEIGHT - 12.5 * cm
    c.setStrokeColor(BORDER_LIGHT)
    c.setFillColor(colors.HexColor("#F9FAFB"))
    c.roundRect(4 * cm, box_y, PAGE_WIDTH - 8 * cm, 3.2 * cm, 6, fill=1, stroke=1)

    lines = [
        ("Date:", generated_at.strftime("%B %d, %Y")),
        ("Time:", generated_at.strftime("%H:%M:%S")),
        ("Session ID:", session_id),
        ("Report Type:", "Generated Automatically"),
    ]
    ly = box_y + 2.6 * cm
    for label, value in lines:
        c.setFont("Helvetica-Bold", 10)
        c.setFillColor(TEXT_MUTED)
        c.drawString(4.5 * cm, ly, label)
        c.setFont("Helvetica", 10)
        c.setFillColor(TEXT_DARK)
        c.drawString(6.5 * cm, ly, str(value))
        ly -= 0.7 * cm

    c.setFont("Helvetica-Oblique", 9)
    c.setFillColor(TEXT_MUTED)
    c.drawCentredString(PAGE_WIDTH / 2, 4 * cm,
                        "This report was automatically generated by an AI-powered multimodal "
                        "emotion recognition pipeline combining facial, vocal, textual, and "
                        "behavioral analysis.")

    _draw_footer(c, 1, session_id)


def _behavior_summary_text(behavior):
    """Readable behaviour summary; supports aggregated and legacy snapshots."""
    if not behavior:
        return None
    if behavior.get("status") not in (None, "ok"):
        return None
    blink = behavior.get("blink_rate_per_min")
    blink_txt = f"{blink} /min" if blink is not None else "--"
    if behavior.get("eye_contact_ratio") is not None:
        return (f"Eye Contact: {round(behavior['eye_contact_ratio'] * 100)}%, "
                f"Smiling: {round((behavior.get('smile_ratio') or 0) * 100)}%, "
                f"Blink Rate: {blink_txt}")
    return (f"Eye Contact: {'Yes' if behavior.get('eye_contact') else 'No'}, "
            f"Smiling: {'Yes' if behavior.get('is_smiling') else 'No'}, "
            f"Blink Rate: {blink_txt}")


def _draw_analysis_page(c: canvas.Canvas, session_data: dict, session_id: str):
    y = PAGE_HEIGHT - 2.2 * cm
    _draw_section_heading(c, "User Analysis", y)
    y -= 1.2 * cm

    face = session_data.get("face_video")
    voice = session_data.get("voice")
    transcription = session_data.get("transcription")
    text = session_data.get("text")
    behavior = session_data.get("behavior")
    fusion = session_data.get("fusion")

    rows = [
        ["Modality", "Result"],
        ["Facial Emotion", _safe(face and face.get("dominant_emotion") and face["dominant_emotion"].capitalize())],
        ["Speech Emotion", _safe(voice and voice.get("emotion") and voice["emotion"].capitalize())],
        ["Speech Transcript", _safe(transcription and f'"{transcription}"')],
        ["Text Sentiment", _safe(text and f"{text.get('sentiment')} ({_fmt_pct(text.get('confidence'))})")],
        ["Behavior Analysis", _safe(_behavior_summary_text(behavior))],
        ["Overall Emotion", _safe(fusion and fusion.get("final_emotion") and fusion["final_emotion"].capitalize())],
        ["Overall Confidence", _safe(fusion and _fmt_pct(fusion.get("confidence")))],
        ["Dominant Modality", _safe(
            fusion and fusion.get("weights_applied") and
            max(fusion["weights_applied"], key=fusion["weights_applied"].get).capitalize()
        )],
    ]

    table = Table(rows, colWidths=[5.5 * cm, 9.5 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND_PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))

    table_width, table_height = table.wrapOn(c, PAGE_WIDTH, PAGE_HEIGHT)
    table.drawOn(c, 2 * cm, y - table_height)

    _draw_footer(c, 2, session_id)


def _draw_charts_page(c: canvas.Canvas, session_data: dict, session_id: str):
    y = PAGE_HEIGHT - 2.2 * cm
    _draw_section_heading(c, "Confidence Charts & Emotion Distribution", y)
    y -= 1.0 * cm

    fusion = session_data.get("fusion")
    face = session_data.get("face_video")

    chart_y = y - 6.2 * cm
    if fusion and fusion.get("unified_probabilities"):
        bar_img = _build_bar_chart(fusion["unified_probabilities"])
        c.drawImage(bar_img, 2 * cm, chart_y, width=16 * cm, height=6 * cm,
                    preserveAspectRatio=True, mask="auto")
    else:
        _draw_placeholder_box(c, 2 * cm, chart_y, 16 * cm, 6 * cm,
                              "Confidence chart not available — run Feature Fusion first.")

    chart2_y = chart_y - 8.2 * cm

    if face and face.get("emotion_distribution"):
        pie_img = _build_pie_chart(face["emotion_distribution"])
        c.drawImage(pie_img, 2 * cm, chart2_y, width=8 * cm, height=7 * cm,
                    preserveAspectRatio=True, mask="auto")
    else:
        _draw_placeholder_box(c, 2 * cm, chart2_y, 8 * cm, 7 * cm,
                              "Emotion distribution not available — analyze a video first.")

    if fusion:
        meter_img = _build_confidence_meter(fusion.get("confidence", 0), fusion.get("final_emotion"))
        c.drawImage(meter_img, 10.5 * cm, chart2_y + 5 * cm, width=7.5 * cm, height=1.5 * cm,
                    preserveAspectRatio=True, mask="auto")
    else:
        _draw_placeholder_box(c, 10.5 * cm, chart2_y + 5 * cm, 7.5 * cm, 1.5 * cm,
                              "Confidence meter not available.")

    _draw_footer(c, 3, session_id)


def _extract_top_features(shap_data, lime_data, top_n=5):
    """Combine SHAP + LIME word importances and return the top N by absolute value."""
    combined = {}
    if shap_data and shap_data.get("words") and shap_data.get("shap_values"):
        for w, v in zip(shap_data["words"], shap_data["shap_values"]):
            if w not in combined or abs(v) > abs(combined[w]):
                combined[w] = v
    if lime_data and lime_data.get("words") and lime_data.get("lime_weights"):
        for w, v in zip(lime_data["words"], lime_data["lime_weights"]):
            if w not in combined or abs(v) > abs(combined[w]):
                combined[w] = v

    sorted_items = sorted(combined.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return sorted_items[:top_n]


def _draw_explainability_page(c: canvas.Canvas, session_data: dict, face_crop_array, session_id: str):
    y = PAGE_HEIGHT - 2.2 * cm
    _draw_section_heading(c, "Screenshot & Explainable AI Summary", y)
    y -= 1.0 * cm

    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(TEXT_DARK)
    c.drawString(2 * cm, y, "Captured Face Screenshot")
    y -= 0.4 * cm

    screenshot_img = _build_face_screenshot(face_crop_array)
    if screenshot_img is not None:
        c.drawImage(screenshot_img, 2 * cm, y - 4.2 * cm, width=4.2 * cm, height=4.2 * cm,
                    preserveAspectRatio=True, mask="auto")
    else:
        _draw_placeholder_box(c, 2 * cm, y - 4.2 * cm, 4.2 * cm, 4.2 * cm, "Image Not Available")

    text_x = 7 * cm
    text_y = y - 0.2 * cm

    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(BRAND_PRIMARY)
    c.drawString(text_x, text_y, "SHAP Explanation Summary")
    text_y -= 0.55 * cm

    shap_data = session_data.get("shap_text")
    c.setFont("Helvetica", 9)
    c.setFillColor(TEXT_DARK)
    if shap_data and shap_data.get("words"):
        summary = (
            f"SHAP identified {len(shap_data['words'])} influential words in the analyzed "
            f"text for the '{shap_data.get('predicted_label', 'N/A')}' prediction."
        )
        text_y = _draw_wrapped_text(c, summary, text_x, text_y, 10.5 * cm, 9)
    else:
        c.drawString(text_x, text_y, "Not Available — run SHAP explanation on the Explainable AI page.")
        text_y -= 0.5 * cm

    text_y -= 0.3 * cm
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(BRAND_PRIMARY)
    c.drawString(text_x, text_y, "LIME Explanation Summary")
    text_y -= 0.55 * cm

    lime_data = session_data.get("lime_text")
    c.setFont("Helvetica", 9)
    c.setFillColor(TEXT_DARK)
    if lime_data and lime_data.get("words"):
        summary = (
            f"LIME's local surrogate model highlighted {len(lime_data['words'])} key words "
            f"driving the '{lime_data.get('predicted_label', 'N/A')}' prediction."
        )
        text_y = _draw_wrapped_text(c, summary, text_x, text_y, 10.5 * cm, 9)
    else:
        c.drawString(text_x, text_y, "Not Available — run LIME explanation on the Explainable AI page.")
        text_y -= 0.5 * cm

    y2 = y - 5.2 * cm
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(TEXT_DARK)
    c.drawString(2 * cm, y2, "Most Important Features")
    y2 -= 0.5 * cm

    important_features = _extract_top_features(shap_data, lime_data)
    if important_features:
        rows = [["Feature (Word)", "Importance"]] + [
            [word, f"{value:+.3f}"] for word, value in important_features
        ]
        feat_table = Table(rows, colWidths=[8 * cm, 4 * cm])
        feat_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BRAND_SECONDARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_LIGHT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        fw, fh = feat_table.wrapOn(c, PAGE_WIDTH, PAGE_HEIGHT)
        feat_table.drawOn(c, 2 * cm, y2 - fh)
    else:
        _draw_placeholder_box(c, 2 * cm, y2 - 3 * cm, 12 * cm, 3 * cm,
                              "Not Available — run SHAP or LIME explanations first.")

    _draw_footer(c, 4, session_id)


def _build_conclusion_text(session_data):
    fusion = session_data.get("fusion")
    face = session_data.get("face_video")
    voice = session_data.get("voice")
    behavior = session_data.get("behavior")

    if not fusion:
        return (
            "Feature Fusion was not run during this session, so a combined multimodal "
            "conclusion is not available. Individual modality results (where available) "
            "are shown in the User Analysis section above."
        )

    emotion = fusion.get("final_emotion", "neutral")
    confidence_pct = round((fusion.get("confidence") or 0) * 100)
    modalities_used = fusion.get("modalities_used", [])

    support_clauses = []
    if "face" in modalities_used and face and face.get("dominant_emotion") == emotion:
        support_clauses.append("facial expression")
    if "voice" in modalities_used and voice and voice.get("emotion") == emotion:
        support_clauses.append("speech emotion")

    support_text = ""
    if support_clauses:
        support_text = f" {' and '.join(support_clauses).capitalize()} strongly support the prediction."

    behavior_text = ""
    if behavior and behavior.get("status") in (None, "ok"):
        eye = "stable attention" if behavior.get("eye_contact") else "reduced eye contact"
        mood_note = "positive engagement" if behavior.get("is_smiling") else "neutral engagement"
        behavior_text = f" Behavioral analysis indicates {eye} and {mood_note}."

    return (
        f"The multimodal analysis indicates that the user is predominantly "
        f"{emotion.capitalize()} with an overall confidence of {confidence_pct}%."
        f"{support_text}{behavior_text}"
    )


def _draw_conclusion_page(c: canvas.Canvas, session_data: dict, session_id: str, homepage_url: str):
    y = PAGE_HEIGHT - 2.2 * cm
    _draw_section_heading(c, "Conclusion & Recommendation", y)
    y -= 1.1 * cm

    fusion = session_data.get("fusion")
    final_emotion = fusion.get("final_emotion") if fusion else None

    conclusion_text = _build_conclusion_text(session_data)

    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(TEXT_DARK)
    c.drawString(2 * cm, y, "Summary")
    y -= 0.55 * cm
    y = _draw_wrapped_text(c, conclusion_text, 2 * cm, y, 16 * cm, 10, leading=14)

    y -= 0.5 * cm
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(TEXT_DARK)
    c.drawString(2 * cm, y, "Recommendation")
    y -= 0.55 * cm

    recommendation = RECOMMENDATIONS.get(
        (final_emotion or "neutral").lower(), RECOMMENDATIONS["neutral"]
    )

    if final_emotion:
        emoji = EMOTION_EMOJI.get(final_emotion.lower(), "😐")
        c.setFillColor(_emotion_color(final_emotion))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(2 * cm, y, f"{emoji}  {final_emotion.capitalize()}")
        y -= 0.5 * cm

    c.setFillColor(TEXT_DARK)
    y = _draw_wrapped_text(c, recommendation, 2 * cm, y, 16 * cm, 10, leading=14)

    y -= 0.6 * cm
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(TEXT_DARK)
    c.drawString(2 * cm, y, "Model / Technology Stack Used")
    y -= 0.5 * cm
    c.setFont("Helvetica", 8.5)
    for model in MODELS_USED:
        c.drawString(2.3 * cm, y, f"•  {model}")
        y -= 0.42 * cm

    try:
        qr_img = _build_qr_code(homepage_url)
        c.drawImage(qr_img, PAGE_WIDTH - 5.5 * cm, 3.2 * cm, width=3 * cm, height=3 * cm,
                    preserveAspectRatio=True, mask="auto")
        c.setFont("Helvetica-Oblique", 7.5)
        c.setFillColor(TEXT_MUTED)
        c.drawCentredString(PAGE_WIDTH - 4 * cm, 3.0 * cm, "Scan to open application")
    except Exception as e:
        logger.warning("QR code generation failed: %s", e)

    _draw_footer(c, 5, session_id)


# =============================================================================
# Public entry point
# =============================================================================
def generate_report(session_data: dict, face_crop_array=None) -> tuple:
    """
    Build the full multi-page PDF report and save it to config.REPORTS_DIR.

    Args:
        session_data: dict with keys face_video, voice, transcription, text,
            behavior, fusion, shap_text, lime_text, lime_face (any may be None)
        face_crop_array: optional grayscale numpy array (last captured webcam
            face crop), or None if unavailable

    Returns:
        (absolute_pdf_path, filename)
    """
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    generated_at = datetime.now()
    session_id = uuid.uuid4().hex[:12].upper()
    filename = f"Emotion_Report_{generated_at.strftime('%Y_%m_%d_%H_%M_%S')}.pdf"
    filepath = os.path.join(config.REPORTS_DIR, filename)

    c = canvas.Canvas(filepath, pagesize=A4)

    _draw_cover_page(c, session_id, generated_at)
    c.showPage()

    _draw_analysis_page(c, session_data, session_id)
    c.showPage()

    _draw_charts_page(c, session_data, session_id)
    c.showPage()

    _draw_explainability_page(c, session_data, face_crop_array, session_id)
    c.showPage()

    _draw_conclusion_page(c, session_data, session_id, config.APP_HOMEPAGE_URL)
    c.showPage()

    c.save()

    logger.info("Generated PDF report: %s", filepath)
    return filepath, filename