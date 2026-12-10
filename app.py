import streamlit as st
import numpy as np
from PIL import Image, ImageFilter
import json
from pathlib import Path

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")
BASE = Path(__file__).resolve().parent
with open(BASE / "thresholds.json", "r") as f:
    CONFIG = json.load(f)

st.markdown("<h1 style='margin-bottom:0'>🔍 SurfaceGuard AI</h1>", unsafe_allow_html=True)
st.markdown("**Industrial Surface Defect Inspection — Prototype**")
st.info("Deployment preview: the trained model checkpoints were not included in the uploaded project archive. This version demonstrates the interface and image-inspection workflow using a visual anomaly preview; it is NOT the trained U-Net/U-Net++ model and its output must not be treated as validated defect detection.")

with st.sidebar:
    st.header("Inspection settings")
    st.caption("Prototype visualization settings")
    sensitivity = st.slider("Preview sensitivity", 1, 10, 5)
    st.markdown("---")
    st.caption("Model inference will be enabled after trained checkpoints and the exact ensemble configuration are added.")

uploaded = st.file_uploader("Upload an industrial surface image", type=["png", "jpg", "jpeg", "bmp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    a = np.asarray(image).astype(np.float32)
    # A non-ML local contrast preview, explicitly not a model prediction.
    gray = np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(radius=8))).astype(np.float32)
    raw = np.asarray(image.convert("L")).astype(np.float32)
    response = np.abs(raw - gray)
    cutoff = np.percentile(response, max(65, 95 - sensitivity * 3))
    mask = response >= cutoff
    heat = np.zeros_like(a, dtype=np.uint8)
    heat[..., 0] = np.where(mask, 255, 0)
    overlay = (0.65 * a + 0.35 * heat).clip(0, 255).astype(np.uint8)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Uploaded image")
        st.image(image, use_container_width=True)
    with c2:
        st.subheader("Visual anomaly preview")
        st.image(overlay, use_container_width=True)
    st.divider()
    st.subheader("Inspection summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Image dimensions", f"{image.width} × {image.height}")
    m2.metric("Highlighted area", f"{100 * mask.mean():.1f}%")
    m3.metric("Preview mode", "Heuristic")
    st.warning("Red regions indicate local intensity differences only. They are not classified as defect_a, defect_b, defect_c, or defect_d. This preview does not use your trained model.")
else:
    st.markdown("### Start an inspection")
    st.write("Upload a surface image to view the prototype inspection workflow.")
    st.markdown("**Target defect classes**")
    st.write("`defect_a` · `defect_b` · `defect_c` · `defect_d`")
    st.caption("Expected model input in the training notebook: RGB, resized to 128 × 800, ImageNet-normalized.")

st.markdown("---")
st.caption("SurfaceGuard AI | Academic prototype | Model-backed inference pending checkpoint availability")
