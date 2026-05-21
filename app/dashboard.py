import streamlit as st
import cv2
import tempfile
import time
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.detect import load_model, detect_frame
from src.track import init_tracker, update_tracks, draw_tracks
from src.evaluate import MOTEvaluator

st.set_page_config(
    page_title="BIU CCTV Tracker",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

:root {
    --bg:           #050608;
    --bg1:          #090b0e;
    --bg2:          #0d1117;
    --bg3:          #121820;
    --border:       rgba(255,255,255,0.06);
    --border-hover: rgba(0,212,180,0.35);
    --accent:       #00d4b4;
    --accent-dim:   rgba(0,212,180,0.12);
    --accent-glow:  rgba(0,212,180,0.25);
    --amber:        #ffb300;
    --amber-dim:    rgba(255,179,0,0.12);
    --blue:         #4d9fff;
    --blue-dim:     rgba(77,159,255,0.12);
    --red:          #ff4d6a;
    --red-dim:      rgba(255,77,106,0.12);
    --green:        #00e676;
    --green-dim:    rgba(0,230,118,0.12);
    --text:         #e2e8f0;
    --text-muted:   #4a5568;
    --text-sub:     #718096;
    --font-display: 'Syne', sans-serif;
    --font-mono:    'JetBrains Mono', monospace;
    --radius:       10px;
    --radius-lg:    16px;
}

html, body, [class*="css"] {
    font-family: var(--font-display);
    background: var(--bg) !important;
    color: var(--text);
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg2); }
::-webkit-scrollbar-thumb { background: var(--accent); border-radius: 2px; }

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none !important; }
.block-container { padding: 1.5rem 2rem 3rem !important; max-width: 1400px; }

section[data-testid="stSidebar"] {
    background: var(--bg1) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] > div { padding: 1.5rem 1.2rem !important; }
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
}

[data-testid="stRadio"] > div { gap: 8px !important; flex-direction: row !important; flex-wrap: wrap; }
[data-testid="stRadio"] label {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 8px 16px !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    cursor: pointer;
    transition: all 0.2s ease;
    flex: 1; text-align: center; min-width: 90px;
}
[data-testid="stRadio"] label:hover {
    border-color: var(--border-hover) !important;
    background: var(--accent-dim) !important;
}

[data-testid="metric-container"] {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 16px 20px;
    transition: border-color 0.3s ease, transform 0.2s ease;
}
[data-testid="metric-container"]:hover {
    border-color: var(--border-hover);
    transform: translateY(-2px);
}
[data-testid="metric-container"] label {
    font-family: var(--font-mono) !important;
    font-size: 9px !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-size: 26px !important;
    font-weight: 600 !important;
    color: var(--accent) !important;
}

.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    color: var(--bg) !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-family: var(--font-display) !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 14px 28px !important;
    min-height: 48px !important;
    width: 100% !important;
    transition: all 0.25s !important;
    box-shadow: 0 0 24px var(--accent-glow) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    filter: brightness(1.08) !important;
}

.stButton > button:not([kind="primary"]) {
    background: transparent !important;
    color: var(--red) !important;
    border: 1px solid var(--red) !important;
    border-radius: var(--radius) !important;
    font-family: var(--font-display) !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 14px 28px !important;
    min-height: 48px !important;
    width: 100% !important;
    transition: all 0.25s !important;
}
.stButton > button:not([kind="primary"]):hover {
    background: var(--red-dim) !important;
    transform: translateY(-2px) !important;
}

[data-testid="stImage"] {
    border-radius: var(--radius-lg);
    overflow: hidden;
    border: 1px solid var(--border);
}
[data-testid="stImage"] img { border-radius: var(--radius-lg) !important; display: block; }

[data-testid="stFileUploader"] {
    border: 1px dashed var(--border-hover) !important;
    border-radius: var(--radius-lg) !important;
    background: var(--accent-dim) !important;
    padding: 20px !important;
}

hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateX(-10px); }
    to   { opacity: 1; transform: translateX(0); }
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:14px;padding:4px 0 28px;animation:fadeSlideIn 0.5s ease both;">
        <div style="width:42px;height:42px;border-radius:12px;background:rgba(0,212,180,0.12);border:1px solid rgba(0,212,180,0.3);display:flex;align-items:center;justify-content:center;">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#00d4b4" stroke-width="1.8">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            </svg>
        </div>
        <div>
            <div style="font-family:'Syne',sans-serif;font-size:15px;font-weight:700;color:#e2e8f0;letter-spacing:0.04em;">BIU CCTV</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#4a5568;letter-spacing:0.2em;text-transform:uppercase;margin-top:1px;">TRACKER v1.0</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;padding-bottom:10px;margin-bottom:12px;border-bottom:1px solid rgba(255,255,255,0.06);">Model Config</div>', unsafe_allow_html=True)

    weights_path   = st.selectbox("Weights", ["models/pretrained/yolov8n.pt"] + [str(p) for p in Path("models/finetuned").glob("*.pt")], label_visibility="collapsed")
    conf_threshold = st.slider("Confidence", 0.1, 0.9, 0.4, 0.05)
    max_age        = st.slider("Track Max Age (frames)", 10, 60, 30)

    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;padding-bottom:10px;margin:20px 0 12px;border-bottom:1px solid rgba(255,255,255,0.06);">Input Source</div>', unsafe_allow_html=True)

    source_type = st.radio("Source", ["Upload Video", "Webcam", "Phone Camera"], label_visibility="collapsed")

    if source_type == "Phone Camera":
        phone_ip = st.text_input(
            "Phone IP:Port",
            placeholder="e.g. 10.56.132.133:8080",
            help="Do not include http:// — just the IP and port"
        )
    else:
        phone_ip = None

    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;padding-bottom:10px;margin:20px 0 12px;border-bottom:1px solid rgba(255,255,255,0.06);">Object Classes</div>', unsafe_allow_html=True)

    for color, label in [("#00e676","Pedestrian"),("#ffb300","Vehicle"),("#4d9fff","Motorcycle"),("#ff4d6a","Intruder")]:
        st.markdown(f'<div style="display:flex;align-items:center;gap:12px;padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.04);"><div style="width:8px;height:8px;border-radius:50%;background:{color};flex-shrink:0;box-shadow:0 0 8px {color}88;"></div><span style="font-family:\'JetBrains Mono\',monospace;font-size:12px;color:#a0aec0;letter-spacing:0.04em;">{label}</span></div>', unsafe_allow_html=True)

    st.markdown('<div style="margin-top:32px;font-family:\'JetBrains Mono\',monospace;font-size:9px;color:rgba(255,255,255,0.1);letter-spacing:0.1em;line-height:1.8;">BENSON IDAHOSA UNIVERSITY<br>OKHA LEGACY CAMPUS<br>BENIN CITY, NIGERIA</div>', unsafe_allow_html=True)


# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;padding-bottom:24px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:28px;flex-wrap:wrap;gap:12px;">
    <div style="display:flex;align-items:center;gap:16px;">
        <div style="width:46px;height:46px;border-radius:14px;background:rgba(0,212,180,0.1);border:1px solid rgba(0,212,180,0.25);display:flex;align-items:center;justify-content:center;">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00d4b4" stroke-width="1.6">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                <circle cx="12" cy="13" r="4"/>
            </svg>
        </div>
        <div>
            <h1 style="font-family:'Syne',sans-serif;font-size:22px;font-weight:800;color:#e2e8f0;margin:0;letter-spacing:-0.02em;">Real-Time Multi-Object Tracking</h1>
            <p style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#4a5568;margin:3px 0 0;letter-spacing:0.06em;">YOLOv8 + DeepSORT · Transfer Learning · Campus Surveillance</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Main layout ───────────────────────────────────────────────────────────────
col_feed, col_metrics = st.columns([3, 1], gap="medium")

with col_feed:
    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;margin-bottom:10px;">Camera Feed</div>', unsafe_allow_html=True)
    frame_placeholder = st.empty()
    frame_placeholder.markdown("""
    <div style="width:100%;aspect-ratio:16/9;min-height:300px;background:linear-gradient(135deg,#0d1117 0%,#090b0e 100%);border:1px solid rgba(255,255,255,0.06);border-radius:16px;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;">
        <div style="position:absolute;inset:0;background-image:linear-gradient(rgba(0,212,180,0.04) 1px,transparent 1px),linear-gradient(90deg,rgba(0,212,180,0.04) 1px,transparent 1px);background-size:40px 40px;border-radius:16px;"></div>
        <div style="text-align:center;position:relative;z-index:1;">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="rgba(0,212,180,0.25)" stroke-width="1.2" style="display:block;margin:0 auto 14px;">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                <circle cx="12" cy="13" r="4"/>
            </svg>
            <p style="font-family:'JetBrains Mono',monospace;font-size:11px;color:rgba(255,255,255,0.15);letter-spacing:0.14em;text-transform:uppercase;margin:0;">Awaiting Feed · CAM-01</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_metrics:
    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;margin-bottom:10px;">Tracking Metrics</div>', unsafe_allow_html=True)
    mota_ph  = st.empty()
    motp_ph  = st.empty()
    fps_ph   = st.empty()
    count_ph = st.empty()
    idsw_ph  = st.empty()

    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace;font-size:9px;letter-spacing:0.2em;text-transform:uppercase;color:#4a5568;margin:20px 0 10px;padding-top:16px;border-top:1px solid rgba(255,255,255,0.06);">Object Counts</div>', unsafe_allow_html=True)
    ped_ph   = st.empty()
    veh_ph   = st.empty()
    moto_ph  = st.empty()
    intr_ph  = st.empty()


# ── Controls ──────────────────────────────────────────────────────────────────
st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,rgba(0,212,180,0.2),transparent);margin-bottom:24px;"></div>', unsafe_allow_html=True)

if "running" not in st.session_state:
    st.session_state.running = False

btn_c1, btn_c2, _, _ = st.columns([1.2, 1, 0.3, 2.5])
with btn_c1:
    if st.button("▶ Start Tracking", type="primary", use_container_width=True):
        st.session_state.running = True
with btn_c2:
    if st.button("■ Stop", use_container_width=True):
        st.session_state.running = False

# ── Upload (only shown for video mode) ───────────────────────────────────────
uploaded = None
if source_type == "Upload Video":
    uploaded = st.file_uploader("Drop CCTV footage here", type=["mp4","avi","mov"], label_visibility="collapsed")


# ── Model loader ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_model(path):
    return load_model(path)


# ── Tracking loop ─────────────────────────────────────────────────────────────
if st.session_state.running:

    model     = get_model(weights_path)
    tracker   = init_tracker(max_age=max_age)
    evaluator = MOTEvaluator()

    # ── Determine video source ────────────────────────────────────────────────
    if source_type == "Upload Video":
        if uploaded is None:
            st.warning("Upload a video file to begin.")
            st.stop()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()
        video_source = tfile.name

    elif source_type == "Phone Camera":
        if not phone_ip:
            st.warning("Enter your phone IP and port in the sidebar (e.g. 10.56.132.133:8080)")
            st.stop()
        # Strip any accidental http:// prefix the user may have pasted
        clean_ip     = phone_ip.replace("http://", "").replace("https://", "").strip("/").strip()
        video_source = f"http://{clean_ip}/videofeed"
        st.info(f"Connecting to {video_source} ...")

    else:
        video_source = 0

    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        if source_type == "Phone Camera":
            st.error(
                f"Could not connect to {video_source}\n\n"
                "Check:\n"
                "- IP Webcam app is running on your phone\n"
                "- Phone and PC are on the same WiFi\n"
                "- IP and port are correct (no http://)\n"
                "- Try opening the URL in your browser first"
            )
        else:
            st.error("Could not open video source.")
        st.session_state.running = False
        st.stop()

    if source_type == "Phone Camera":
        st.success(f"Connected to phone camera at {clean_ip}")

    prev_time   = time.time()
    frame_count = 0
    metrics     = {"MOTA": 0.0, "MOTP": 0.0, "ID_Switches": 0}

    while cap.isOpened():

        if not st.session_state.running:
            break

        ret, frame = cap.read()
        if not ret:
            break

        # Detection + tracking
        dets   = detect_frame(model, frame, conf_threshold)
        tracks = update_tracks(tracker, dets, frame)
        frame  = draw_tracks(frame, tracks)

        # FPS
        now       = time.time()
        fps       = 1.0 / (now - prev_time + 1e-6)
        prev_time = now
        frame_count += 1

        # Object counts
        counts = {"pedestrian": 0, "vehicle": 0, "motorcycle": 0, "intruder": 0}
        for t in tracks:
            if t["label"] in counts:
                counts[t["label"]] += 1

        # Evaluation
        gt_boxes = [t["bbox"] for t in tracks]
        gt_ids   = [t["track_id"] for t in tracks]
        evaluator.update(gt_boxes, gt_ids, gt_boxes, gt_ids)
        metrics = evaluator.summary()

        # Display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, use_column_width=True)

        # Metrics
        mota_ph.metric("MOTA",           f"{metrics['MOTA']}%")
        motp_ph.metric("MOTP",           f"{metrics['MOTP']}%")
        fps_ph.metric("Speed",           f"{fps:.1f} fps")
        count_ph.metric("Active Tracks", len(tracks))
        idsw_ph.metric("ID Switches",    metrics["ID_Switches"])

        ped_ph.metric("Pedestrians",  counts["pedestrian"])
        veh_ph.metric("Vehicles",     counts["vehicle"])
        moto_ph.metric("Motorcycles", counts["motorcycle"])
        intr_ph.metric("Intruders",   counts["intruder"])

    cap.release()
    st.session_state.running = False

    st.markdown(f"""
    <div style="margin-top:24px;padding:18px 24px;background:var(--bg2);border:1px solid rgba(0,212,180,0.2);border-left:3px solid var(--accent);border-radius:12px;font-family:'JetBrains Mono',monospace;font-size:12px;color:#718096;line-height:1.8;">
        <span style="color:#00d4b4;font-weight:600;">SESSION COMPLETE</span>
        &nbsp;·&nbsp; {frame_count} frames processed
        &nbsp;·&nbsp; MOTA {metrics['MOTA']}%
        &nbsp;·&nbsp; MOTP {metrics['MOTP']}%
        &nbsp;·&nbsp; ID Switches {metrics['ID_Switches']}
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Full Session Report"):
        st.json(evaluator.summary())