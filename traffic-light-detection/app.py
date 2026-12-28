import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from model.predict import inference, MODEL_PATH

st.set_page_config(page_title="Traffic Light Detection", page_icon="🚦", layout="wide")

st.title("🚦 Traffic Light Detection")
st.caption("Detect traffic lights and classify their state (red / yellow / green) using a fine-tuned YOLO model.")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at `{MODEL_PATH}`. Put your exported `best.pt` there (see README).")
    st.stop()

# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
imgsz = st.sidebar.select_slider("Inference image size", options=[640, 960, 1280], value=960,
                                 help="Larger sizes help with small traffic lights but are slower.")

tab_img, tab_vid = st.tabs(["🖼️ Image", "🎥 Video"])

# ---------------- Image tab ----------------
with tab_img:
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img")
    if file is not None:
        image = Image.open(file).convert("RGB")
        annotated, detections = inference(image, conf=conf, imgsz=imgsz)

        col1, col2 = st.columns(2)
        col1.subheader("Original")
        col1.image(image, use_container_width=True)
        col2.subheader("Detections")
        col2.image(annotated, use_container_width=True)

        if detections:
            st.subheader(f"Found {len(detections)} traffic light(s)")
            st.dataframe(
                [{"state": d["label"], "confidence": round(d["confidence"], 3), "box (x1,y1,x2,y2)": d["box"]}
                 for d in detections],
                use_container_width=True,
            )
        else:
            st.info("No traffic lights detected. Try lowering the confidence threshold.")

# ---------------- Video tab ----------------
with tab_vid:
    vfile = st.file_uploader("Upload a dashcam video", type=["mp4", "avi", "mov"], key="vid")
    frame_skip = st.number_input("Process every N-th frame", min_value=1, max_value=10, value=2)
    if vfile is not None and st.button("Run detection"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(vfile.read())
        tmp.close()

        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        placeholder = st.empty()
        progress = st.progress(0.0)
        counts = {}

        i = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if i % frame_skip == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                annotated, detections = inference(rgb, conf=conf, imgsz=imgsz)
                placeholder.image(annotated, use_container_width=True)
                for d in detections:
                    counts[d["label"]] = counts.get(d["label"], 0) + 1
            i += 1
            progress.progress(min(i / total, 1.0))

        cap.release()
        os.unlink(tmp.name)
        st.success("Done!")
        if counts:
            st.write("Detections per class (across processed frames):", counts)
