"""
Streamlit Dashboard – Driver Drowsiness Detection
Run: streamlit run dashboard.py
"""

import streamlit as st
import cv2
import numpy as np
import time
import os
import sys
import threading
from collections import deque
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config.config import INFERENCE_CONFIG, LANDMARK_CONFIG, MODEL_DIR
from utils.features import (get_face_mesh, compute_ear, compute_mar,
                             estimate_head_pose, extract_eye_region,
                             DrowsinessTracker)

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
)

# ── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
  body { background: #0f1117; }
  .metric-box {
    background: #1e1e2e;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    border: 1px solid #333;
  }
  .alert-0 { border-color: #00c853; color: #00c853; }
  .alert-1 { border-color: #ffd600; color: #ffd600; }
  .alert-2 { border-color: #ff6d00; color: #ff6d00; }
  .alert-3 { border-color: #d50000; color: #d50000; animation: pulse 0.5s infinite; }
  @keyframes pulse { 0%{opacity:1} 50%{opacity:0.4} 100%{opacity:1} }
</style>
""", unsafe_allow_html=True)

st.title("🚗 Driver Drowsiness Detection System")
st.markdown("**MMABA** – Multi-Modal Attention-Based Architecture")

ALERT_LABELS = {
    0: ("✅ ALERT",             "alert-0"),
    1: ("⚠️ MILD DROWSINESS",   "alert-1"),
    2: ("🟠 MODERATE DROWSINESS", "alert-2"),
    3: ("🔴 SEVERE – PULL OVER!", "alert-3"),
}

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    camera_id  = st.number_input("Camera Index", 0, 4, 0)
    model_path = st.text_input("Model Path",
        value=os.path.join(MODEL_DIR, "lightweight_ddd_final.h5"))
    ear_thresh = st.slider("EAR Threshold", 0.15, 0.35, 0.25, 0.01)
    mar_thresh = st.slider("MAR Threshold", 0.40, 0.90, 0.65, 0.01)
    run_btn    = st.button("▶ Start Detection", use_container_width=True)
    stop_btn   = st.button("⏹ Stop",            use_container_width=True)
    st.markdown("---")
    st.markdown("**Dataset:** MRL Eye (84,898 imgs)")
    st.markdown("**Backbone:** EfficientNetB3 + CBAM")
    st.markdown("**Novelty:** Weighted fusion of 5 cues")

# ── Layout ───────────────────────────────────────────────────
col_feed, col_metrics = st.columns([3, 2])

with col_feed:
    st.subheader("Live Feed")
    frame_placeholder = st.empty()

with col_metrics:
    st.subheader("Real-Time Metrics")
    alert_box    = st.empty()
    col_a, col_b = st.columns(2)
    ear_metric   = col_a.empty()
    mar_metric   = col_b.empty()
    col_c, col_d = st.columns(2)
    score_metric = col_c.empty()
    fps_metric   = col_d.empty()
    chart_ph     = st.empty()

# ── Chart data ───────────────────────────────────────────────
MAX_HIST = 100
ear_hist   = deque([0.3]*MAX_HIST, maxlen=MAX_HIST)
score_hist = deque([0.0]*MAX_HIST, maxlen=MAX_HIST)

def update_chart():
    fig = go.Figure()
    x = list(range(MAX_HIST))
    fig.add_trace(go.Scatter(
        x=x, y=list(ear_hist), name="EAR",
        line=dict(color="#00e5ff", width=2)))
    fig.add_trace(go.Scatter(
        x=x, y=list(score_hist), name="Fusion Score",
        line=dict(color="#ff6d00", width=2)))
    fig.add_hline(y=ear_thresh, line_dash="dot",
                  line_color="red", annotation_text="EAR thr")
    fig.update_layout(
        height=220, margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,20,35,1)",
        font_color="white",
        legend=dict(orientation="h", y=1.1),
    )
    return fig

# ── Detection state ───────────────────────────────────────────
_running = False

if run_btn:
    _running = True

if stop_btn:
    _running = False

if _running:
    # Load model
    model = None
    if os.path.exists(model_path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path, compile=False)
            st.sidebar.success("Model loaded ✓")
        except Exception as e:
            st.sidebar.warning(f"Could not load model: {e}")
    else:
        st.sidebar.info("No model found – threshold-only mode")

    face_mesh = get_face_mesh()
    tracker   = DrowsinessTracker()
    INFERENCE_CONFIG["EAR_THRESHOLD"] = ear_thresh
    INFERENCE_CONFIG["MAR_THRESHOLD"] = mar_thresh

    cap = cv2.VideoCapture(int(camera_id))
    if not cap.isOpened():
        st.error("Cannot open camera.")
        _running = False

    fps_time, fps_counter, fps_val = time.time(), 0, 0.0

    LEFT_EAR = LANDMARK_CONFIG["LEFT_EYE_EAR"]
    RIGHT_EAR = LANDMARK_CONFIG["RIGHT_EYE_EAR"]
    MOUTH     = LANDMARK_CONFIG["MOUTH_MAR"]
    LEFT_EYE  = LANDMARK_CONFIG["LEFT_EYE"]

    while _running:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        ear, mar, pitch, dl_prob = 0.3, 0.0, 0.0, 0.0

        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            ear  = (compute_ear(lms, LEFT_EAR, w, h) +
                    compute_ear(lms, RIGHT_EAR, w, h)) / 2
            mar  = compute_mar(lms, MOUTH, w, h)
            pitch, _, _ = estimate_head_pose(lms, frame.shape)
            if model:
                crop = extract_eye_region(frame, lms, LEFT_EYE, w, h)
                inp  = np.expand_dims(crop.astype(np.float32)/255.0, 0)
                out  = model.predict(inp, verbose=0)
                dl_prob = float(out[0][0])

        alert_level, fusion_score, blink_rate = tracker.update(
            ear, mar, pitch, dl_prob)

        # Update histories
        ear_hist.append(ear)
        score_hist.append(fusion_score)

        # FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_val = fps_counter
            fps_counter = 0
            fps_time = time.time()

        # Draw EAR line on frame
        color_bgr = [(0,200,0),(0,200,255),(0,140,255),(0,0,255)][alert_level]
        cv2.putText(rgb, ALERT_LABELS[alert_level][0],
                    (10, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, color_bgr[::-1], 2)

        frame_placeholder.image(rgb, channels="RGB", use_column_width=True)

        lbl, cls = ALERT_LABELS[alert_level]
        alert_box.markdown(
            f'<div class="metric-box {cls}"><h2>{lbl}</h2></div>',
            unsafe_allow_html=True)

        ear_metric.metric("EAR", f"{ear:.3f}",
                          delta=f"thr {ear_thresh:.2f}")
        mar_metric.metric("MAR", f"{mar:.3f}",
                          delta=f"thr {mar_thresh:.2f}")
        score_metric.metric("Fusion Score", f"{fusion_score:.2f}")
        fps_metric.metric("FPS", f"{fps_val}")
        chart_ph.plotly_chart(update_chart(),
                              use_container_width=True, key="chart")

    cap.release()
    face_mesh.close()
else:
    frame_placeholder.markdown(
        "### 📷 Press **▶ Start Detection** to begin",
        unsafe_allow_html=False)
    alert_box.markdown(
        '<div class="metric-box alert-0"><h2>✅ READY</h2></div>',
        unsafe_allow_html=True)
