import io
import json
import os
import tempfile
from datetime import datetime, timezone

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
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OmniFall Clinical Fall & Long-Lie Monitor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ID = "Emad500/omnifall-videomae-v2"
NUM_FRAMES = 16
SAMPLE_FPS = 7.5
WINDOW_SEC = NUM_FRAMES / SAMPLE_FPS  # ~2.13s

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
    "fall": "#EF4444",        # Bright Red
    "fallen": "#991B1B",      # Dark Crimson (Long-Lie Risk)
    "lie_down": "#3B82F6",    # Blue (Voluntary)
    "lying": "#1D4ED8",       # Deep Blue (Voluntary)
    "sit_down": "#F59E0B",    # Amber
    "sitting": "#D97706",     # Dark Amber
    "walk": "#10B981",        # Emerald
    "standing": "#059669",    # Green
    "stand_up": "#34D399",    # Light Green
    "kneel_down": "#8B5CF6",  # Violet
    "kneeling": "#7C3AED",
    "squat_down": "#6366F1",
    "squatting": "#4F46E5",
    "crawl": "#EC4899",
    "jump": "#14B8A6",
    "other": "#64748B",       # Slate
}

LEGEND_GROUPS = [
    ("Fall (Emergency)", "#EF4444"),
    ("Fallen (Long-Lie Risk)", "#991B1B"),
    ("Lying / Lie Down (Safe)", "#2563EB"),
    ("Sitting / Sit Down", "#F59E0B"),
    ("Walk / Stand / Stand Up", "#10B981"),
    ("Other / Extended Actions", "#64748B"),
]

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .status-banner {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .status-critical {
        background-color: rgba(239, 68, 68, 0.14);
        border-left-color: #DC2626;
    }
    .status-warning {
        background-color: rgba(245, 158, 11, 0.14);
        border-left-color: #D97706;
    }
    .status-safe {
        background-color: rgba(16, 185, 129, 0.14);
        border-left-color: #059669;
    }
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-top: 0.25rem;
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .legend-dot {
        width: 12px;
        height: 12px;
        border-radius: 3px;
        display: inline-block;
    }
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


def _gaussian_blur_rgb(rgb_frame: np.ndarray, radius: int = 12) -> np.ndarray:
    try:
        k = radius * 2 + 1
        return cv2.GaussianBlur(rgb_frame, (k, k), 0)
    except Exception:
        return np.array(Image.fromarray(rgb_frame).filter(ImageFilter.GaussianBlur(radius=radius)))


def resolve_label(idx: int, config_id2label: dict) -> str:
    raw = config_id2label.get(idx) or config_id2label.get(str(idx))
    if raw and not str(raw).startswith("LABEL_"):
        return str(raw)
    return OMNIFALL_ID2LABEL.get(idx, f"class_{idx}")


def apply_privacy_blur(rgb_frame: np.ndarray, enabled: bool, mode: str) -> tuple[np.ndarray, str]:
    if not enabled:
        return rgb_frame.copy(), "Raw Feed (Privacy Blur Off)"

    out = rgb_frame.copy()
    if mode == "Full-Frame Anonymization (CCTV Mode)":
        return _gaussian_blur_rgb(out, radius=16), "Full-Frame Blur Active"

    # Face-only Haar cascade with automatic CCTV fallback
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
                    out[y1:y2, x1:x2] = _gaussian_blur_rgb(out[y1:y2, x1:x2], radius=22)
                return out, f"Face Blur Active ({len(faces)} face(s) anonymized)"
        except Exception:
            pass

    # Automatic fallback when frontal face isn't detected or Haar classifier is unavailable
    return _gaussian_blur_rgb(out, radius=13), "Auto-Fallback Privacy Blur Active"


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
) -> tuple[pd.DataFrame, float, np.ndarray | None, float | None]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    if total_frames < 2:
        cap.release()
        return pd.DataFrame(), 0.0, None, None

    # Build sliding window start times
    if duration <= WINDOW_SEC:
        starts = [0.0]
    else:
        starts = list(np.arange(0.0, max(0.01, duration - WINDOW_SEC + 0.01), stride_sec))
        if not starts or (duration - starts[-1]) > (stride_sec * 0.5):
            last_start = max(0.0, duration - WINDOW_SEC)
            if not starts or abs(last_start - starts[-1]) > 0.25:
                starts.append(last_start)

    rows = []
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

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        pred_id = int(np.argmax(probs))
        pred_label = resolve_label(pred_id, config_id2label)
        confidence = float(probs[pred_id])
        p_fall = float(probs[1]) if len(probs) > 1 else 0.0
        p_fallen = float(probs[2]) if len(probs) > 2 else 0.0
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
            }
        )
        progress_bar.progress((idx + 1) / len(starts))

    cap.release()
    return pd.DataFrame(rows), round(duration, 2), peak_frame, peak_time


def evaluate_clinical_state(df: pd.DataFrame, long_lie_threshold: float) -> dict:
    if df.empty:
        return {
            "level": "SAFE",
            "title": "NO ACTIVITY ANALYZED",
            "message": "Upload a valid video to run clinical fall detection.",
            "fall_windows": 0,
            "fallen_windows": 0,
            "max_fallen_sec": 0.0,
            "peak_emergency_pct": 0.0,
        }

    fall_windows = int((df["predicted_action"] == "fall").sum())
    fallen_windows = int((df["predicted_action"] == "fallen").sum())
    peak_emergency_pct = float(df["p_emergency"].max())

    # Compute longest continuous 'fallen' duration
    max_fallen_sec = 0.0
    run_start = None
    run_end = None
    for _, row in df.iterrows():
        if row["predicted_action"] == "fallen":
            if run_start is None:
                run_start = row["start_s"]
            run_end = row["end_s"]
            max_fallen_sec = max(max_fallen_sec, round(run_end - run_start, 2))
        else:
            run_start = None
            run_end = None

    if max_fallen_sec >= long_lie_threshold:
        return {
            "level": "CRITICAL",
            "title": "CRITICAL LONG-LIE EMERGENCY",
            "message": (
                f"Subject remained in a 'fallen' state for {max_fallen_sec:.2f}s "
                f"(exceeds {long_lie_threshold:.1f}s threshold). Immediate caregiver intervention advised."
            ),
            "fall_windows": fall_windows,
            "fallen_windows": fallen_windows,
            "max_fallen_sec": max_fallen_sec,
            "peak_emergency_pct": peak_emergency_pct,
        }

    if fall_windows > 0 or fallen_windows > 0:
        return {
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

    return {
        "level": "SAFE",
        "title": "NORMAL ACTIVITY — SAFE",
        "message": "No fall or post-fall long-lie episode detected. Voluntary resting/lying states were safely distinguished.",
        "fall_windows": 0,
        "fallen_windows": 0,
        "max_fallen_sec": 0.0,
        "peak_emergency_pct": peak_emergency_pct,
    }


def build_timeline_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, row in df.iterrows():
        label = row["predicted_action"]
        color = CATEGORY_COLORS.get(label, "#64748B")
        width = max(0.2, row["end_s"] - row["start_s"])
        fig.add_trace(
            go.Bar(
                x=[width],
                y=["Action Timeline"],
                base=row["start_s"],
                orientation="h",
                marker=dict(color=color, line=dict(color="rgba(255,255,255,0.35)", width=1)),
                text=label,
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    f"Window: {row['start_s']:.2f}s – {row['end_s']:.2f}s<br>"
                    f"Confidence: {row['confidence']:.1f}%<br>"
                    f"Fall Prob: {row['p_fall']:.1f}% | Fallen Prob: {row['p_fallen']:.1f}%"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        barmode="overlay",
        height=150,
        margin=dict(l=10, r=10, t=10, b=35),
        xaxis_title="Video Timestamp (seconds)",
        yaxis=dict(showticklabels=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_risk_curve_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_emergency"],
            mode="lines+markers",
            name="Combined Fall ∪ Fallen (%)",
            line=dict(color="#DC2626", width=3),
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_fall"],
            mode="lines+markers",
            name="Fall Probability (%)",
            line=dict(color="#F97316", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mid_s"],
            y=df["p_fallen"],
            mode="lines+markers",
            name="Fallen (Long-Lie) Probability (%)",
            line=dict(color="#7F1D1D", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=10, r=10, t=20, b=35),
        xaxis_title="Video Timestamp (seconds)",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_html_report(filename: str, duration: float, state: dict, df: pd.DataFrame, privacy_note: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    table_html = df.to_html(index=False, classes="tbl", border=0)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>OmniFall Clinical Incident Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1e293b; max-width: 860px; margin: 32px auto; padding: 0 20px; }}
  h1 {{ margin-bottom: 4px; color: #0f172a; }}
  .meta {{ color: #64748b; font-size: 0.9rem; margin-bottom: 20px; }}
  .card {{ padding: 16px 20px; border-radius: 10px; background: #f8fafc; border-left: 6px solid #dc2626; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
  .kpi b {{ display: block; font-size: 1.25rem; color: #0f172a; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  .tbl th, .tbl td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  .tbl th {{ background: #f8fafc; }}
</style>
</head>
<body>
  <h1>OmniFall Clinical Incident Report</h1>
  <div class="meta">Generated: {timestamp} | Model: {MODEL_ID} | Video: {filename} ({duration}s) | Privacy: {privacy_note}</div>
  <div class="card">
    <strong>Status: {state['title']}</strong><br/>
    {state['message']}
  </div>
  <div class="grid">
    <div class="kpi"><span>Alert Level</span><b>{state['level']}</b></div>
    <div class="kpi"><span>Fall Windows</span><b>{state['fall_windows']}</b></div>
    <div class="kpi"><span>Max Fallen (s)</span><b>{state['max_fallen_sec']:.2f}s</b></div>
    <div class="kpi"><span>Peak Risk</span><b>{state['peak_emergency_pct']:.1f}%</b></div>
  </div>
  <h3>Window-by-Window Classification Log</h3>
  {table_html}
</body>
</html>"""


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ System Controls")
    st.caption(f"Model: `{MODEL_ID}`")

    st.subheader("Clinical Detection")
    long_lie_threshold = st.slider(
        "Long-Lie Alert Threshold (sec)",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.5,
        help="Continuous 'fallen' duration required to escalate from Fall Detected to Critical Long-Lie Emergency.",
    )
    stride_sec = st.slider(
        "Sliding Window Stride (sec)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.25,
        help="Smaller stride gives finer temporal resolution; 1.0s is optimal for fast CPU inference.",
    )

    st.subheader("Privacy Protection")
    privacy_enabled = st.toggle("Enable Privacy Blur Mode", value=True)
    blur_mode = st.radio(
        "Blur Scope",
        options=[
            "Face Only (Haar Cascade + Auto-Fallback)",
            "Full-Frame Anonymization (CCTV Mode)",
        ],
        disabled=not privacy_enabled,
    )

    st.subheader("Emergency Alerting")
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
        st.info("Set `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` in App Secrets, or enter below to test:")
        bot_token = st.text_input("Telegram Bot Token", value=env_token, type="password")
        chat_id = st.text_input("Telegram Chat ID", value=env_chat)

    auto_telegram = st.toggle("Auto-Send Telegram Alert on Fall / Long-Lie", value=True)
    play_audio_alarm = st.toggle("Dashboard Audio Alarm (Critical Long-Lie)", value=True)

    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, msg = send_telegram_alert(
            bot_token,
            chat_id,
            "🩺 <b>OmniFall Monitor — Test Alert</b>\nYour caregiver alert channel is connected and ready.",
        )
        if ok:
            st.success(msg)
        else:
            st.error(msg)


# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
st.title("🩺 OmniFall Clinical Fall & Long-Lie Monitor")
st.caption(
    "Real-time sliding-window VideoMAE (v2) inference distinguishing voluntary lying from post-fall "
    "long-lie emergencies, with privacy-preserving anonymization and instant caregiver alerting."
)

uploaded = st.file_uploader(
    "Upload surveillance or test video clip (.mp4, .mov, .avi, .mkv)",
    type=["mp4", "mov", "avi", "mkv"],
)

if uploaded is None:
    st.info("Upload a video clip above to run 16-class OmniFall temporal analysis.")
    st.stop()

col_vid, col_info = st.columns([1.3, 1])
with col_vid:
    st.video(uploaded)
with col_info:
    st.markdown("#### Analysis Configuration")
    st.write(f"- **File:** `{uploaded.name}`")
    st.write(f"- **Window Size:** `{NUM_FRAMES}` frames @ `{SAMPLE_FPS}` fps (`{WINDOW_SEC:.2f}s`)")
    st.write(f"- **Window Stride:** `{stride_sec:.2f}s`")
    st.write(f"- **Long-Lie Threshold:** `{long_lie_threshold:.1f}s`")
    st.write(f"- **Privacy Blur:** `{'ON — ' + blur_mode if privacy_enabled else 'OFF'}`")
    run_btn = st.button("🚀 Analyze Video", type="primary", use_container_width=True)

if run_btn:
    model, processor, device = load_model_and_processor(MODEL_ID)
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    try:
        progress = st.progress(0.0, text="Running VideoMAE sliding-window inference...")
        df, duration, peak_frame, peak_time = analyze_video(
            tmp_path, model, processor, device, stride_sec, progress
        )
        progress.empty()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    st.session_state["analysis_result"] = {
        "filename": uploaded.name,
        "df": df,
        "duration": duration,
        "peak_frame": peak_frame,
        "peak_time": peak_time,
        "alert_sent": False,
    }

result = st.session_state.get("analysis_result")
if not result or result["filename"] != uploaded.name:
    st.stop()

df = result["df"]
duration = result["duration"]
peak_frame = result["peak_frame"]
peak_time = result["peak_time"]

if df.empty:
    st.error("Could not decode frames from the uploaded video. Please try a standard H.264 MP4 file.")
    st.stop()

state = evaluate_clinical_state(df, long_lie_threshold)

# Status Banner
banner_cls = {
    "CRITICAL": "status-critical",
    "WARNING": "status-warning",
    "SAFE": "status-safe",
}[state["level"]]
icon = {"CRITICAL": "🚨", "WARNING": "⚠️", "SAFE": "✅"}[state["level"]]

st.markdown(
    f"""
    <div class="status-banner {banner_cls}">
        <h3 style="margin:0 0 4px 0;">{icon} {state['title']}</h3>
        <div style="font-size:0.95rem;">{state['message']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dashboard Audio Alarm on Critical Long-Lie
if state["level"] == "CRITICAL" and play_audio_alarm:
    play_critical_alarm()

# KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Clinical Status", state["level"])
k2.metric("Fall Windows", state["fall_windows"])
k3.metric("Max Fallen Duration", f"{state['max_fallen_sec']:.2f} s")
k4.metric("Peak Emergency Risk", f"{state['peak_emergency_pct']:.1f}%")

# Prepare Privacy-Processed Incident Snapshot
snapshot_processed = None
privacy_note = "N/A"
if peak_frame is not None:
    snapshot_processed, privacy_note = apply_privacy_blur(peak_frame, privacy_enabled, blur_mode)

# Auto-Send Telegram Alert once per analysis run
if auto_telegram and state["level"] in ("CRITICAL", "WARNING") and not result.get("alert_sent"):
    if bot_token and chat_id:
        severity_emoji = "🚨" if state["level"] == "CRITICAL" else "⚠️"
        caption = (
            f"{severity_emoji} <b>OmniFall Alert: {state['title']}</b>\n"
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

# Timeline + Color Legend
st.subheader("16-Class Action Timeline")
legend_html = "".join(
    f'<span class="legend-item"><span class="legend-dot" style="background:{c};"></span>{name}</span>'
    for name, c in LEGEND_GROUPS
)
st.markdown(f'<div class="legend-bar">{legend_html}</div>', unsafe_allow_html=True)
st.plotly_chart(build_timeline_figure(df), use_container_width=True)

# Risk Curve + Privacy Snapshot
c_left, c_right = st.columns([1.4, 1])
with c_left:
    st.subheader("Fall & Long-Lie Probability Curve")
    st.plotly_chart(build_risk_curve_figure(df), use_container_width=True)

with c_right:
    st.subheader("Peak Incident Snapshot")
    if snapshot_processed is not None:
        st.image(
            snapshot_processed,
            caption=f"t = {peak_time}s | {privacy_note}",
            use_container_width=True,
        )
        if bot_token and chat_id:
            if st.button("📲 Resend Snapshot to Telegram", use_container_width=True):
                caption = (
                    f"🩺 <b>OmniFall Manual Alert ({state['level']})</b>\n"
                    f"📹 Video: <code>{result['filename']}</code> | t = <b>{peak_time}s</b>\n"
                    f"🔒 Privacy: {privacy_note}"
                )
                ok, msg = send_telegram_alert(bot_token, chat_id, caption, snapshot_processed)
                st.success(msg) if ok else st.error(msg)

# Predictions Table & Incident Report Exports
st.subheader("Window-by-Window Predictions")
st.dataframe(df, use_container_width=True, hide_index=True)

d1, d2 = st.columns(2)
html_report = build_html_report(result["filename"], duration, state, df, privacy_note)
json_report = json.dumps(
    {
        "model_id": MODEL_ID,
        "video_filename": result["filename"],
        "duration_sec": duration,
        "privacy_mode": privacy_note,
        "clinical_state": state,
        "windows": df.to_dict(orient="records"),
    },
    indent=2,
)
with d1:
    st.download_button(
        "📄 Download Clinical Incident Report (HTML)",
        data=html_report,
        file_name=f"omnifall_report_{os.path.splitext(result['filename'])[0]}.html",
        mime="text/html",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "📊 Download Raw Telemetry (JSON)",
        data=json_report,
        file_name=f"omnifall_telemetry_{os.path.splitext(result['filename'])[0]}.json",
        mime="application/json",
        use_container_width=True,
    )