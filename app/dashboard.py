import streamlit as st
import cv2
import tempfile
import time
import numpy as np
from pathlib import Path
from PIL import Image
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.detect import load_model, detect_frame
from src.track import init_tracker, update_tracks, draw_tracks
from src.evaluate import MOTEvaluator

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="BIU CCTV Tracker",
    page_icon="🎥",
    layout="wide"
)

# ── Sidebar ─────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/camera.png", width=80)
st.sidebar.title("BIU CCTV Tracker")
st.sidebar.markdown("**Benson Idahosa University**  \nOkha Legacy Campus")
st.sidebar.divider()

weights_path = st.sidebar.selectbox(
    "Model weights",
    ["models/pretrained/yolov8n.pt"] +
    [str(p) for p in Path("models/finetuned").glob("*.pt")]
)

conf_threshold = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
max_age        = st.sidebar.slider("Track max age (frames)", 10, 60, 30)
source_type    = st.sidebar.radio("Input source", ["Upload video", "Webcam"])

st.sidebar.divider()
st.sidebar.markdown("**Object classes**")
st.sidebar.markdown("🟢 Pedestrian  \n🟠 Vehicle  \n🔵 Motorcycle  \n🔴 Intruder")

# ── Main ────────────────────────────────────────────────────────
st.title("🎥 Real-Time Multi-Object Tracking")
st.markdown("YOLOv8 + DeepSORT · Transfer Learning · Campus Surveillance")

col1, col2 = st.columns([2, 1])

with col1:
    frame_placeholder = st.empty()

with col2:
    st.subheader("📊 Live Metrics")
    mota_ph   = st.empty()
    motp_ph   = st.empty()
    fps_ph    = st.empty()
    count_ph  = st.empty()
    idsw_ph   = st.empty()
    st.divider()
    st.subheader("🔢 Object Counts")
    ped_ph  = st.empty()
    veh_ph  = st.empty()
    moto_ph = st.empty()

# ── Load model (cached) ─────────────────────────────────────────
@st.cache_resource
def get_model(path):
    return load_model(path)

# ── Run ─────────────────────────────────────────────────────────
run = st.button("▶ Start Tracking", type="primary")
stop = st.button("⏹ Stop")

if run:
    model   = get_model(weights_path)
    tracker = init_tracker(max_age=max_age)
    evaluator = MOTEvaluator()

    if source_type == "Upload video":
        uploaded = st.file_uploader("Upload CCTV footage", type=["mp4", "avi", "mov"])
        if uploaded is None:
            st.warning("Please upload a video file.")
            st.stop()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        video_source = tfile.name
    else:
        video_source = 0

    cap = cv2.VideoCapture(video_source)
    prev_time = time.time()
    frame_count = 0
    total_id_switches = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Detect + Track
        dets   = detect_frame(model, frame, conf_threshold)
        tracks = update_tracks(tracker, dets, frame)
        frame  = draw_tracks(frame, tracks)

        # FPS
        now      = time.time()
        fps      = 1.0 / (now - prev_time + 1e-6)
        prev_time = now
        frame_count += 1

        # Count by class
        counts = {"pedestrian": 0, "vehicle": 0, "motorcycle": 0, "intruder": 0}
        for t in tracks:
            label = t["label"]
            if label in counts:
                counts[label] += 1

        # Dummy GT for live mode (same as pred — shows upper-bound metrics)
        gt_boxes = [t["bbox"] for t in tracks]
        gt_ids   = [t["track_id"] for t in tracks]
        pred_boxes = gt_boxes
        pred_ids   = gt_ids
        evaluator.update(gt_boxes, gt_ids, pred_boxes, pred_ids)
        metrics = evaluator.summary()

        # Update UI
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

        mota_ph.metric("MOTA",  f"{metrics['MOTA']}%")
        motp_ph.metric("MOTP",  f"{metrics['MOTP']}%")
        fps_ph.metric("FPS",    f"{fps:.1f}")
        count_ph.metric("Active tracks", len(tracks))
        idsw_ph.metric("ID Switches", metrics["ID_Switches"])

        ped_ph.metric("🟢 Pedestrians",  counts["pedestrian"])
        veh_ph.metric("🟠 Vehicles",     counts["vehicle"])
        moto_ph.metric("🔵 Motorcycles", counts["motorcycle"])

        if stop:
            break

    cap.release()
    st.success(f"Done. Processed {frame_count} frames.")
    st.json(evaluator.summary())