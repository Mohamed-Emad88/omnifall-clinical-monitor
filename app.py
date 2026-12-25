import io
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageFilter
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

# ---------------------------------------------------------------------------
# Page Configuration & Clinical Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OmniFall-Care | Clinical Fall & Long-Lie Monitor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ID = "Emad500/omnifall-videomae-v2"
NUM_FRAMES = 16
SAMPLE_FPS = 7.5
WINDOW_SEC = NUM_FRAMES / SAMPLE_FPS  # ~2.13s
SAMPLES_DIR = Path("samples")

OMNIFALL_ID2LABEL = {
    0: "walk",
    1: "fall",
    2: "fallen",
    3: "sit_down",
    4: "sitting",
    5: "lie_down",
    6: "lying",
    7: "stand_up",
    8: "standing",
    9: "other",
    10: "kneel_down",
    11: "kneeling",
    12: "squat_down",
    13: "squatting",
    14: "crawl",
    15: "jump",
}

CATEGORY_COLORS = {
    "fall": "#DC2626",        # Clinical Red
    "fallen": "#7F1D1D",      # Deep Crimson (Long-Lie Risk)
    "lie_down": "#2563EB",    # Clinical Blue (Voluntary)
    "lying": "#1D4ED8",       # Deep Blue (Voluntary)
    "sit_down": "#D97706",    # Amber
    "sitting": "#B45309",     # Dark Amber
    "walk": "#059669",        # Emerald
    "standing": "#047857",    # Deep Emerald
    "stand_up": "#10B981",    # Light Emerald
    "kneel_down": "#7C3AED",  # Violet
    "kneeling": "#6D28D9",
    "squat_down": "#4F46E5",  # Indigo
    "squatting": "#4338CA",
    "crawl": "#DB2777",
    "jump": "#0D9488",
    "other": "#64748B",       # Slate
}

LEGEND_GROUPS = [
    ("Fall (Impact)", "#DC2626"),
    ("Fallen (Long-Lie Risk)", "#7F1D1D"),
    ("Lying / Lie Down (Voluntary)", "#2563EB"),
    ("Sitting / Sit Down", "#D97706"),
    ("Walk / Stand / Stand Up", "#059669"),
    ("Other Actions", "#64748B"),
]

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Force clean Light Clinical Theme even when Streamlit Cloud defaults to Dark Mode */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }

    header[data-testid="stHeader"] {
        background-color: #F8FAFC !important;
        border-bottom: 1px solid #E2E8F0;
    }
    header[data-testid="stHeader"] * {
        color: #334155 !important;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Sidebar Polish — explicit dark text on white background */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] small {
        color: #475569 !important;
    }
    section[data-testid="stSidebar"] code {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        border: 1px solid #E2E8F0;
        padding: 2px 6px;
        border-radius: 5px;
    }
    section[data-testid="stSidebar"] button {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] button p,
    section[data-testid="stSidebar"] button span {
        color: #FFFFFF !important;
    }

    /* Main area text & widgets */
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] .stRadio label span {
        color: #0F172A !important;
    }

    /* File Uploader Light Styling */
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 1.5px dashed #CBD5E1 !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #334155 !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }

    /* Primary Action Button */
    button[kind="primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"] * {
        color: #FFFFFF !important;
    }

    /* Info / Alert Boxes */
    [data-testid="stAlert"] {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] * {
        color: #1E3A8A !important;
    }

    /* Top Header Card */
    .hero-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        padding: 1.4rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
        color: #FFFFFF !important;
    }
    .hero-subtitle {
        font-size: 0.9rem;
        color: #CBD5E1 !important;
        margin: 0.3rem 0 0 0;
    }
    .badge-row {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #F1F5F9 !important;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    /* Status Banners */
    .status-banner {
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid;
        border-left-width: 6px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .status-critical {
        background-color: #FEF2F2;
        border-color: #FECACA;
        border-left-color: #DC2626;
        color: #7F1D1D;
    }
    .status-warning {
        background-color: #FFFBEB;
        border-color: #FDE68A;
        border-left-color: #D97706;
        color: #78350F;
    }
    .status-safe {
        background-color: #ECFDF5;
        border-color: #A7F3D0;
        border-left-color: #059669;
        color: #064E3B;
    }
    .status-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .status-desc {
        font-size: 0.92rem;
        margin: 0;
        opacity: 0.92;
    }

    /* KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    /* Section Card Wrapper */
    .panel-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.4rem;
    }
    .panel-caption {
        font-size: 0.84rem;
        color: #64748B;
        margin-bottom: 0.75rem;
    }

    /* Legend Bar */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-top: 0.2rem;
        margin-bottom: 0.6rem;
        font-size: 0.82rem;
        color: #334155;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.55rem 0.9rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-weight: 500;
    }
    .legend-dot {
        width: 11px;
        height: 11px;
        border-radius: 3px;
        display: inline-block;
    }

    /* Info Box */
    .config-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        font-size: 0.88rem;
        line-height: 1.65;
        color: #334155;
    }
    .config-card b { color: #0F172A; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model & Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading OmniFall VideoMAE v2 model...")
def load_model_and_processor(model_id: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = VideoMAEImageProcessor.from_pretrained(model_id)
    model = VideoMAEForVideoClassification.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return model, processor, device


@st.cache_resource
def load_face_cascade():
    try:
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cv2.CascadeClassifier(cascade_path)
            if not clf.empty():
                return clf
    except Exception:
        pass
    return None


def _pixelate_rgb(rgb_frame: np.ndarray, blocks: int = 48) -> np.ndarray:
    h, w = rgb_frame.shape[:2]
    if h == 0 or w == 0:
        return rgb_frame
    small_w = max(1, min(w, blocks))
    small_h = max(1, min(h, int(round(blocks * (h / w)))))
    try:
        small = cv2.resize(rgb_frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    except Exception:
        pil_img = Image.fromarray(rgb_frame)
        small = pil_img.resize((small_w, small_h), resample=Image.BILINEAR)
        return np.array(small.resize((w, h), resample=Image.NEAREST))
        
def resolve_label(idx: int, config_id2label: dict) -> str:
    raw = config_id2label.get(idx) or config_id2label.get(str(idx))
    if raw and not str(raw).startswith("LABEL_"):
        return str(raw)
    return OMNIFALL_ID2LABEL.get(idx, f"class_{idx}")


def apply_privacy_blur(rgb_frame: np.ndarray, enabled: bool, mode: str) -> tuple[np.ndarray, str]:
    if not enabled:
        return rgb_frame.copy(), "Raw Feed (Privacy Mode Off)"

    out = rgb_frame.copy()
    if mode == "Full-Frame Anonymization (CCTV Mode)":
        return _pixelate_rgb(out, blocks=48), "Full-Frame Pixelation Active"

    cascade = load_face_cascade()
    if cascade is not None:
        try:
            gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    pad_x, pad_y = int(w * 0.2), int(h * 0.2)
                    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                    x2, y2 = min(out.shape[1], x + w + pad_x), min(out.shape[0], y + h + pad_y)
                    out[y1:y2, x1:x2] = _pixelate_rgb(out[y1:y2, x1:x2], blocks=8)
                return out, f"Face Pixelation Active ({len(faces)} face(s) anonymized)"
        except Exception:
            pass

    return _pixelate_rgb(out, blocks=48), "Auto-Fallback Privacy Pixelation Active"



def send_telegram_alert(
    bot_token: str,
    chat_id: str,
    caption: str,
    rgb_image: np.ndarray | None = None,
) -> tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "Missing Telegram Bot Token or Chat ID."

    try:
        if rgb_image is not None:
            buf = io.BytesIO()
            Image.fromarray(rgb_image).save(buf, format="JPEG", quality=88)
            buf.seek(0)
            url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            resp = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
                files={"photo": ("incident_snapshot.jpg", buf, "image/jpeg")},
                timeout=15,
            )
        else:
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            resp = requests.post(
                url,
                data={"chat_id": chat_id, "text": caption, "parse_mode": "HTML"},
                timeout=15,
            )

        if resp.status_code == 200 and resp.json().get("ok"):
            return True, "Alert delivered to Telegram."
        return False, f"Telegram API error: {resp.text[:200]}"
    except Exception as exc:
        return False, f"Failed to reach Telegram: {exc}"


def play_critical_alarm():
    components.html(
        """
        <script>
        (function() {
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                const ctx = new AudioCtx();
                const now = ctx.currentTime;
                [0, 0.35, 0.7].forEach((offset) => {
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sine";
                    osc.frequency.setValueAtTime(880, now + offset);
                    gain.gain.setValueAtTime(0.18, now + offset);
                    gain.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.25);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(now + offset);
                    osc.stop(now + offset + 0.26);
                });
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def analyze_video(
    video_path: str,
    model,
    processor,
    device: str,
    stride_sec: float,
    progress_bar,
) -> tuple[pd.DataFrame, float, np.ndarray | None, float | None, float]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    if total_frames < 2:
        cap.release()
        return pd.DataFrame(), 0.0, None, None, 0.0

    if duration <= WINDOW_SEC:
        starts = [0.0]
    else:
        starts = list(np.arange(0.0, max(0.01, duration - WINDOW_SEC + 0.01), stride_sec))
        if not starts or (duration - starts[-1]) > (stride_sec * 0.5):
            last_start = max(0.0, duration - WINDOW_SEC)
            if not starts or abs(last_start - starts[-1]) > 0.25:
                starts.append(last_start)

    rows = []
    latencies_ms = []
    peak_emergency_prob = -1.0
    peak_frame = None
    peak_time = None
    config_id2label = getattr(model.config, "id2label", {})

    for idx, start_s in enumerate(starts):
        end_s = min(duration, start_s + WINDOW_SEC)
        sample_times = np.linspace(start_s, max(start_s, end_s - (1.0 / fps)), NUM_FRAMES)
        frames = []
        last_valid = None

        for t in sample_times:
            frame_idx = min(total_frames - 1, max(0, int(round(t * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                last_valid = rgb
            elif last_valid is not None:
                frames.append(last_valid)

        if len(frames) < NUM_FRAMES:
            if not frames:
                continue
            while len(frames) < NUM_FRAMES:
                frames.append(frames[-1])

        inputs = processor(frames, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        pred_id = int(np.argmax(probs))
        pred_label = resolve_label(pred_id, config_id2label)
        confidence = float(probs[pred_id])
        p_fall = float(probs[1]) if len(probs) > 1 else 0.0
        p_fallen = float(probs[2]) if len(probs) > 2 else 0.0
        p_lying = (float(probs[5]) if len(probs) > 5 else 0.0) + (float(probs[6]) if len(probs) > 6 else 0.0)
        p_emergency = min(1.0, p_fall + p_fallen)

        if p_emergency > peak_emergency_prob:
            peak_emergency_prob = p_emergency
            peak_frame = frames[NUM_FRAMES // 2]
            peak_time = round((start_s + end_s) / 2.0, 2)

        rows.append(
            {
                "window_id": idx + 1,
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "mid_s": round((start_s + end_s) / 2.0, 2),
                "predicted_action": pred_label,
                "confidence": round(confidence * 100.0, 1),
                "p_fall": round(p_fall * 100.0, 1),
                "p_fallen": round(p_fallen * 100.0, 1),
                "p_emergency": round(p_emergency * 100.0, 1),
                "p_voluntary_lying": round(min(1.0, p_lying) * 100.0, 1),
                "latency_ms": round(lat_ms, 1),
            }
        )
        progress_bar.progress((idx + 1) / len(starts))

    cap.release()
    avg_lat_ms = round(float(np.mean(latencies_ms)), 1) if latencies_ms else 0.0
    return pd.DataFrame(rows), round(duration, 2), peak_frame, peak_time, avg_lat_ms


def evaluate_clinical_state(df: pd.DataFrame, long_lie_threshold: float) -> tuple[dict, pd.DataFrame]:
    if df.empty:
        return {
            "level": "SAFE",
            "title": "NO ACTIVITY ANALYZED",
            "message": "Upload a valid video to run clinical fall detection.",
            "fall_windows": 0,
            "fallen_windows": 0,
            "max_fallen_sec": 0.0,
            "peak_emergency_pct": 0.0,
        }, df

    df_out = df.copy()
    fall_windows = int((df_out["predicted_action"] == "fall").sum())
    fallen_windows = int((df_out["predicted_action"] == "fallen").sum())
    peak_emergency_pct = float(df_out["p_emergency"].max())

    # Finite State Machine (FSM) per window
    fsm_states = []
    max_fallen_sec = 0.0
    run_start = None
    for _, row in df_out.iterrows():
        action = row["predicted_action"]
        if action == "fallen":
            if run_start is None:
                run_start = row["start_s"]
            elapsed = round(row["end_s"] - run_start, 2)
            max_fallen_sec = max(max_fallen_sec, elapsed)
            fsm_states.append("LONG_LIE_CRITICAL" if elapsed >= long_lie_threshold else "POST_FALL_MONITOR")
        elif action == "fall":
            run_start = None
            fsm_states.append("FALL_IMPACT")
        else:
            run_start = None
            fsm_states.append("NORMAL")

    df_out["fsm_state"] = fsm_states

    if max_fallen_sec >= long_lie_threshold:
        state = {
            "level": "CRITICAL",
            "title": "CRITICAL LONG-LIE EMERGENCY",
            "message": (
                f"Subject remained in a 'fallen' state for {max_fallen_sec:.2f}s "
                f"(exceeds {long_lie_threshold:.1f}s FSM threshold). Immediate caregiver intervention advised."
            ),
            "fall_windows": fall_windows,
            "fallen_windows": fallen_windows,
            "max_fallen_sec": max_fallen_sec,
            "peak_emergency_pct": peak_emergency_pct,
        }
    elif fall_windows > 0 or fallen_windows > 0:
        state = {
            "level": "WARNING",
            "title": "FALL DETECTED — MONITOR SUBJECT",
            "message": (
                f"Detected {fall_windows} fall window(s) and {max_fallen_sec:.2f}s in 'fallen' state "
                f"(below {long_lie_threshold:.1f}s Long-Lie threshold). Subject may have recovered; verify safety."
            ),
            "fall_windows": fall_windows,
            "fallen_windows": fallen_windows,
            "max_fallen_sec": max_fallen_sec,
            "peak_emergency_pct": peak_emergency_pct,
        }
    else:
        state = {
            "level": "SAFE",
            "title": "NORMAL ACTIVITY — SAFE",
            "message": (
                "No fall or post-fall long-lie episode detected. Voluntary resting/lying states were "
                "safely distinguished without false alarms."
            ),
            "fall_windows": 0,
            "fallen_windows": 0,
            "max_fallen_sec": 0.0,
            "peak_emergency_pct": peak_emergency_pct,
        }

    return state, df_out


def build_timeline_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, row in df.iterrows():
        label = row["predicted_action"]
        color = CATEGORY_COLORS.get(label, "#64748B")
        width = max(0.2, row["end_s"] - row["start_s"])
        fig.add_trace(
            go.Bar(
                x=[width],
                y=["Action"],
                base=row["start_s"],
                orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=1.2)),
                text=label,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=11, family="Inter"),
                hovertemplate=(
                    f"<b>{label}</b> ({row['fsm_state']})<br>"
                    f"Window: {row['start_s']:.2f}s – {row['end_s']:.2f}s<br>"
                    f"Confidence: {row['confidence']:.1f}%<br>"
                    f"Fall: {row['p_fall']:.1f}% | Fallen: {row['p_fallen']:.1f}% | Voluntary Lying: {row['p_voluntary_lying']:.1f}%"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        barmode="overlay",
        height=125,
        margin=dict(l=10, r=10, t=8, b=36),
        xaxis=dict(
            title="Video Timestamp (seconds)",
            gridcolor="#E2E8F0",
            zerolinecolor="#CBD5E1",
            color="#334155",
        ),
        yaxis=dict(showticklabels=False),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter", color="#334155"),
    )
    return fig


def build_risk_curve_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_emergency"],
            mode="lines+markers",
            name="Emergency (Fall ∪ Fallen)",
            line=dict(color="#DC2626", width=3),
            marker=dict(size=6),
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_fall"],
            mode="lines",
            name="Fall Impact",
            line=dict(color="#F97316", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_fallen"],
            mode="lines",
            name="Fallen (Long-Lie)",
            line=dict(color="#7F1D1D", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_voluntary_lying"],
            mode="lines+markers",
            name="Voluntary Lying (Safe)",
            line=dict(color="#2563EB", width=2.2),
            marker=dict(size=5, symbol="diamond"),
        )
    )

    # Highlight CRITICAL FSM windows
    crit_df = df[df["fsm_state"] == "LONG_LIE_CRITICAL"]
    if not crit_df.empty:
        fig.add_vrect(
            x0=float(crit_df["start_s"].min()),
            x1=float(crit_df["end_s"].max()),
            fillcolor="rgba(220, 38, 38, 0.12)",
            line_width=0,
            annotation_text="LONG-LIE FSM TRIGGER",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#991B1B"),
        )

    fig.update_layout(
        height=310,
        margin=dict(l=12, r=12, t=32, b=40),
        xaxis=dict(title="Video Timestamp (seconds)", gridcolor="#E2E8F0", color="#334155"),
        yaxis=dict(title="Probability (%)", range=[0, 105], gridcolor="#E2E8F0", color="#334155"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter", color="#334155"),
    )
    return fig


def build_html_report(
    filename: str,
    duration: float,
    state: dict,
    df: pd.DataFrame,
    privacy_note: str,
    avg_lat_ms: float,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    table_html = df.to_html(index=False, classes="tbl", border=0)
    accent = {"CRITICAL": "#DC2626", "WARNING": "#D97706", "SAFE": "#059669"}[state["level"]]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>OmniFall-Care Clinical Incident Report</title>
<style>
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0F172A; max-width: 920px; margin: 32px auto; padding: 0 20px; background: #FFFFFF; }}
  h1 {{ margin-bottom: 4px; color: #0F172A; }}
  .meta {{ color: #64748B; font-size: 0.88rem; margin-bottom: 20px; }}
  .card {{ padding: 16px 20px; border-radius: 10px; background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 6px solid {accent}; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; padding: 12px; border-radius: 8px; text-align: center; }}
  .kpi span {{ font-size: 0.75rem; color: #64748B; text-transform: uppercase; }}
  .kpi b {{ display: block; font-size: 1.2rem; color: #0F172A; margin-top: 4px; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  .tbl th, .tbl td {{ padding: 8px 10px; border-bottom: 1px solid #E2E8F0; text-align: left; }}
  .tbl th {{ background: #F8FAFC; color: #334155; }}
</style>
</head>
<body>
  <h1>OmniFall-Care Clinical Incident Report</h1>
  <div class="meta">Generated: {timestamp} | Model: {MODEL_ID} | Video: {filename} ({duration}s) | Privacy: {privacy_note}</div>
  <div class="card">
    <strong>Status: {state['title']}</strong><br/>
    {state['message']}
  </div>
  <div class="grid">
    <div class="kpi"><span>Alert Level</span><b>{state['level']}</b></div>
    <div class="kpi"><span>Fall Windows</span><b>{state['fall_windows']}</b></div>
    <div class="kpi"><span>Max Fallen</span><b>{state['max_fallen_sec']:.2f}s</b></div>
    <div class="kpi"><span>Peak Risk</span><b>{state['peak_emergency_pct']:.1f}%</b></div>
    <div class="kpi"><span>Avg Latency</span><b>{avg_lat_ms:.1f} ms</b></div>
  </div>
  <h3>Window-by-Window Classification & FSM Log</h3>
  {table_html}
</body>
</html>"""


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ System Controls")
    st.caption(f"Checkpoint: `{MODEL_ID}`")
    st.divider()

    st.markdown("#### Clinical FSM Parameters")
    long_lie_threshold = st.slider(
        "Long-Lie Alert Threshold (sec)",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.5,
        help="Continuous 'fallen' duration required to escalate to Critical Long-Lie Emergency.",
    )
    stride_sec = st.slider(
        "Sliding Window Stride (sec)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.25,
        help="Smaller stride gives finer temporal resolution; 1.0s balances precision and speed.",
    )

    st.divider()
    st.markdown("#### Privacy Protection")
    privacy_enabled = st.toggle("Enable Privacy Blur Mode", value=True)
    blur_mode = st.radio(
        "Blur Scope",
        options=[
            "Face Only (Haar Cascade + Auto-Fallback)",
            "Full-Frame Anonymization (CCTV Mode)",
        ],
        disabled=not privacy_enabled,
    )

    st.divider()
    st.markdown("#### Caregiver Alerting (Telegram)")

    def _get_secret(key: str) -> str:
        val = os.getenv(key, "")
        if val:
            return val
        try:
            return str(st.secrets.get(key, ""))
        except Exception:
            return ""

    env_token = _get_secret("TELEGRAM_BOT_TOKEN")
    env_chat = _get_secret("TELEGRAM_CHAT_ID")

    if env_token and env_chat:
        st.success("Telegram Secrets loaded securely.")
        bot_token = env_token
        chat_id = env_chat
    else:
        st.caption("Configure `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` in Secrets, or enter below:")
        bot_token = st.text_input("Telegram Bot Token", value=env_token, type="password")
        chat_id = st.text_input("Telegram Chat ID", value=env_chat)

    auto_telegram = st.toggle("Auto-Send Alert on Fall / Long-Lie", value=True)
    play_audio_alarm = st.toggle("Audio Alarm on Critical Long-Lie", value=True)

    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, msg = send_telegram_alert(
            bot_token,
            chat_id,
            "🩺 <b>OmniFall-Care — Test Alert</b>\nCaregiver notification channel is connected and operational.",
        )
        if ok:
            st.success(msg)
        else:
            st.error(msg)


# ---------------------------------------------------------------------------
# Main Interface — Header
# ---------------------------------------------------------------------------
active_device = "CUDA GPU" if torch.cuda.is_available() else "CPU"
st.markdown(
    f"""
    <div class="hero-header">
        <div>
            <div class="hero-title">🩺 OmniFall-Care Clinical Monitor</div>
            <div class="hero-subtitle">
                Sliding-Window VideoMAE v2 Fall &amp; Long-Lie Detection with Voluntary-Lying Rejection &amp; Privacy Anonymization
            </div>
        </div>
        <div class="badge-row">
            <span class="tech-badge">VideoMAE v2 (16-Class)</span>
            <span class="tech-badge">2.13s Window</span>
            <span class="tech-badge">Runtime: {active_device}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Video Source Selection (Upload OR Curated samples/ Suite)
# ---------------------------------------------------------------------------
sample_files = (
    sorted([p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}])
    if SAMPLES_DIR.exists()
    else []
)

video_bytes = None
video_name = None

if sample_files:
    src_mode = st.radio(
        "Video Input Source",
        options=["Upload Video File", "Curated Validation Suite (samples/)"],
        horizontal=True,
        label_visibility="collapsed",
    )
else:
    src_mode = "Upload Video File"

if src_mode == "Upload Video File":
    uploaded = st.file_uploader(
        "Upload surveillance or test video clip (.mp4, .mov, .avi, .mkv)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    if uploaded is not None:
        video_bytes = uploaded.getvalue()
        video_name = uploaded.name
else:
    chosen = st.selectbox("Select a curated validation clip", options=sample_files, format_func=lambda p: p.name)
    if chosen is not None:
        video_bytes = chosen.read_bytes()
        video_name = chosen.name

if video_bytes is None:
    st.info(
        "Upload a video clip above (or add clips to a local `samples/` folder) to run 16-class OmniFall temporal analysis."
    )
    st.stop()

col_vid, col_info = st.columns([1.35, 1], gap="large")
with col_vid:
    st.video(video_bytes)
with col_info:
    st.markdown('<div class="panel-title">Analysis Configuration</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="config-card">
            <b>Video Clip:</b> <code>{video_name}</code><br/>
            <b>Temporal Window:</b> {NUM_FRAMES} frames @ {SAMPLE_FPS} fps ({WINDOW_SEC:.2f}s)<br/>
            <b>Sliding Stride:</b> {stride_sec:.2f}s<br/>
            <b>Long-Lie FSM Threshold:</b> {long_lie_threshold:.1f}s<br/>
            <b>Privacy Protection:</b> {'ON — ' + blur_mode if privacy_enabled else 'OFF (Raw Feed)'}
        </div>
        """,
        unsafe_allow_html=True,
    )
    run_btn = st.button("🚀 Run Clinical Analysis", type="primary", use_container_width=True)

if run_btn:
    model, processor, device = load_model_and_processor(MODEL_ID)
    suffix = os.path.splitext(video_name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        progress = st.progress(0.0, text="Running VideoMAE v2 sliding-window inference...")
        df_raw, duration, peak_frame, peak_time, avg_lat_ms = analyze_video(
            tmp_path, model, processor, device, stride_sec, progress
        )
        progress.empty()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    st.session_state["analysis_result"] = {
        "filename": video_name,
        "df": df_raw,
        "duration": duration,
        "peak_frame": peak_frame,
        "peak_time": peak_time,
        "avg_lat_ms": avg_lat_ms,
        "alert_sent": False,
    }

result = st.session_state.get("analysis_result")
if not result or result["filename"] != video_name:
    st.stop()

df_raw = result["df"]
duration = result["duration"]
peak_frame = result["peak_frame"]
peak_time = result["peak_time"]
avg_lat_ms = result["avg_lat_ms"]

if df_raw.empty:
    st.error("Could not decode frames from the selected video. Please try a standard H.264 MP4 file.")
    st.stop()

state, df = evaluate_clinical_state(df_raw, long_lie_threshold)

# ---------------------------------------------------------------------------
# Clinical Status Banner
# ---------------------------------------------------------------------------
banner_cls = {"CRITICAL": "status-critical", "WARNING": "status-warning", "SAFE": "status-safe"}[state["level"]]
icon = {"CRITICAL": "🚨", "WARNING": "⚠️", "SAFE": "✅"}[state["level"]]

st.markdown(
    f"""
    <div class="status-banner {banner_cls}">
        <div class="status-title">{icon} {state['title']}</div>
        <div class="status-desc">{state['message']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if state["level"] == "CRITICAL" and play_audio_alarm:
    play_critical_alarm()

# ---------------------------------------------------------------------------
# KPI Cards Row
# ---------------------------------------------------------------------------
rt_factor = round((WINDOW_SEC * 1000.0) / avg_lat_ms, 2) if avg_lat_ms > 0 else 0.0
level_color = {"CRITICAL": "#DC2626", "WARNING": "#D97706", "SAFE": "#059669"}[state["level"]]

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Clinical Status</div>
            <div class="kpi-value" style="color:{level_color};">{state['level']}</div>
            <div class="kpi-sub">FSM Decision</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Fall Windows</div>
            <div class="kpi-value">{state['fall_windows']}</div>
            <div class="kpi-sub">Out of {len(df)} windows</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Max Fallen Duration</div>
            <div class="kpi-value">{state['max_fallen_sec']:.2f} s</div>
            <div class="kpi-sub">Threshold: {long_lie_threshold:.1f} s</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Peak Emergency Risk</div>
            <div class="kpi-value">{state['peak_emergency_pct']:.1f}%</div>
            <div class="kpi-sub">At t = {peak_time} s</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Avg Inference Latency</div>
            <div class="kpi-value">{avg_lat_ms:.0f} ms</div>
            <div class="kpi-sub">{rt_factor}× real-time ({active_device})</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Privacy Snapshot & Auto Telegram Alert
# ---------------------------------------------------------------------------
snapshot_processed = None
privacy_note = "N/A"
if peak_frame is not None:
    snapshot_processed, privacy_note = apply_privacy_blur(peak_frame, privacy_enabled, blur_mode)

if auto_telegram and state["level"] in ("CRITICAL", "WARNING") and not result.get("alert_sent"):
    if bot_token and chat_id:
        severity_emoji = "🚨" if state["level"] == "CRITICAL" else "⚠️"
        caption = (
            f"{severity_emoji} <b>OmniFall-Care Alert: {state['title']}</b>\n"
            f"📹 Video: <code>{result['filename']}</code>\n"
            f"⏱ Peak Incident Time: <b>{peak_time}s</b>\n"
            f"⏳ Max Fallen Duration: <b>{state['max_fallen_sec']:.2f}s</b>\n"
            f"📊 Peak Risk Score: <b>{state['peak_emergency_pct']:.1f}%</b>\n"
            f"🔒 Privacy: {privacy_note}"
        )
        ok, msg = send_telegram_alert(bot_token, chat_id, caption, snapshot_processed)
        result["alert_sent"] = True
        if ok:
            st.toast("Telegram emergency alert sent!", icon="📲")
        else:
            st.warning(f"Telegram alert skipped/failed: {msg}")

# ---------------------------------------------------------------------------
# Timeline + Color Legend
# ---------------------------------------------------------------------------
st.markdown('<div class="panel-title">16-Class Action Timeline</div>', unsafe_allow_html=True)
legend_html = "".join(
    f'<span class="legend-item"><span class="legend-dot" style="background:{c};"></span>{name}</span>'
    for name, c in LEGEND_GROUPS
)
st.markdown(f'<div class="legend-bar">{legend_html}</div>', unsafe_allow_html=True)
st.plotly_chart(build_timeline_figure(df), use_container_width=True)

# ---------------------------------------------------------------------------
# Probability Curve + Privacy Snapshot
# ---------------------------------------------------------------------------
c_left, c_right = st.columns([1.45, 1], gap="large")
with c_left:
    st.markdown('<div class="panel-title">Emergency vs. Voluntary-Lying Probability Trajectory</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-caption">Compares Fall/Fallen risk against safe voluntary lying to verify false-alarm rejection.</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_risk_curve_figure(df), use_container_width=True)

with c_right:
    st.markdown('<div class="panel-title">Privacy-Preserved Incident Snapshot</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="panel-caption">Peak risk frame at t = {peak_time}s — {privacy_note}</div>',
        unsafe_allow_html=True,
    )
    if snapshot_processed is not None:
        st.image(snapshot_processed, use_container_width=True)
        if bot_token and chat_id:
            if st.button("📲 Resend Snapshot to Telegram", use_container_width=True):
                caption = (
                    f"🩺 <b>OmniFall-Care Manual Alert ({state['level']})</b>\n"
                    f"📹 Video: <code>{result['filename']}</code> | t = <b>{peak_time}s</b>\n"
                    f"🔒 Privacy: {privacy_note}"
                )
                ok, msg = send_telegram_alert(bot_token, chat_id, caption, snapshot_processed)
                st.success(msg) if ok else st.error(msg)

# ---------------------------------------------------------------------------
# Predictions Table & Incident Report Exports
# ---------------------------------------------------------------------------
st.markdown('<div class="panel-title">Window-by-Window Classification &amp; FSM Log</div>', unsafe_allow_html=True)
st.dataframe(df, use_container_width=True, hide_index=True)

d1, d2, d3 = st.columns(3)
html_report = build_html_report(result["filename"], duration, state, df, privacy_note, avg_lat_ms)
json_report = json.dumps(
    {
        "model_id": MODEL_ID,
        "video_filename": result["filename"],
        "duration_sec": duration,
        "avg_latency_ms": avg_lat_ms,
        "privacy_mode": privacy_note,
        "clinical_state": state,
        "windows": df.to_dict(orient="records"),
    },
    indent=2,
)
csv_report = df.to_csv(index=False)

base_name = os.path.splitext(result["filename"])[0]
with d1:
    st.download_button(
        "📄 Download Clinical Report (HTML)",
        data=html_report,
        file_name=f"omnifall_report_{base_name}.html",
        mime="text/html",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "📊 Download Telemetry (JSON)",
        data=json_report,
        file_name=f"omnifall_telemetry_{base_name}.json",
        mime="application/json",
        use_container_width=True,
    )
with d3:
    st.download_button(
        "🧾 Download Incident Log (CSV)",
        data=csv_report,
        file_name=f"omnifall_log_{base_name}.csv",
        mime="text/csv",
        use_container_width=True,
    )
