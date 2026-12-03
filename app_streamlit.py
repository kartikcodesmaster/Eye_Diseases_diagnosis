"""
Eye Disease Detection - Standalone Streamlit Application
Classifies retinal images into: Cataract, Diabetic Retinopathy, Glaucoma, and Normal.
Run:
    streamlit run app_streamlit.py
"""

import os
import json
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Eye Disease Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#17243a; --muted:#62718a; --blue:#2563eb; --teal:#0f9b8e; }
.stApp { background: linear-gradient(135deg,#f4f8ff 0%,#f7fbfa 54%,#eef7f8 100%); color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stAppViewContainer"] .main .block-container { max-width:1180px; padding:2.2rem 2rem 4rem; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
.hero { padding:2rem 2.2rem; border-radius:24px; color:white; background:linear-gradient(115deg,#123b68 0%,#176b83 55%,#18a59a 100%); box-shadow:0 16px 40px #123b6825; margin:0 0 1.5rem; }
.hero .eyebrow { text-transform:uppercase; letter-spacing:.16em; font-size:.76rem; font-weight:700; opacity:.78; }
.hero h1 { color:white !important; font-size:2.35rem; margin:.4rem 0 .45rem; }
.hero p { color:#e2f3f4; font-size:1rem; margin:0; max-width:680px; }
.card { background:#fff; border:1px solid #e4ebf3; border-radius:20px; padding:1.35rem 1.5rem; box-shadow:0 8px 28px #17365d0c; }
.section-label { color:var(--muted); font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.12em; margin-bottom:.35rem; }
.hint { color:var(--muted); font-size:.9rem; }
[data-testid="stFileUploader"] { margin-top:.8rem; }
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] { border:2px dashed #8aa9cc !important; background:#f2f7ff !important; border-radius:16px !important; }
[data-testid="stFileUploader"] section *,
[data-testid="stFileUploaderDropzone"] * { color:#20324b !important; opacity:1 !important; }
[data-testid="stFileUploader"] button,
[data-testid="stFileUploaderDropzone"] button { background:#fff !important; border:1px solid #9bb4d0 !important; border-radius:10px !important; color:#174ea6 !important; font-weight:700 !important; }
[data-testid="stFileUploader"] small { color:#53657d !important; }
[data-testid="stButton"] button[kind="primary"] { border:0; border-radius:12px; background:linear-gradient(100deg,#2563eb,#128b91); font-weight:700; min-height:3rem; box-shadow:0 7px 18px #2563eb2a; }
[data-testid="stSelectbox"] > div > div { border-radius:12px; }
[data-testid="stMetric"] { background:#f6f9fd; border:1px solid #e7edf5; border-radius:14px; padding:1rem; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"] { color:#17243a !important; opacity:1 !important; }
.result-box { padding:1.25rem 1.4rem; border-radius:16px; background:#f1f8f7; border:1px solid #d9eeea; margin:.8rem 0 1rem; color:#26364b; }
.result-box .section-label { color:#53657d; }
.result-box span { color:#34465c; }
.stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:#53657d !important; opacity:1 !important; }
.empty-state { padding:1rem 1.15rem; border-radius:14px; background:#f1f6fc; border:1px solid #dce7f4; color:#53657d; font-size:.94rem; line-height:1.5; margin-top:.85rem; }
.footer-note { color:#8090a5; font-size:.8rem; text-align:center; margin-top:2rem; }
</style>
""", unsafe_allow_html=True)

DISEASE_INFO = {
    "Normal": ("🟢 Normal", "#16a34a", "Healthy retina with no visible signs of eye disease."),
    "Cataract": ("🟡 Cataract", "#d97706", "Clouding of the eye lens causing blurred or dim vision."),
    "Diabetic Retinopathy": ("🔴 Diabetic Retinopathy", "#dc2626", "Retinal blood vessel damage related to diabetes."),
    "Glaucoma": ("🟣 Glaucoma", "#7c3aed", "Optic nerve damage often associated with high eye pressure."),
}


@st.cache_resource
def discover_and_load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "backend", "model")
    registry = {}
    if not os.path.isdir(model_dir):
        return registry

    files = sorted(
        [f for f in os.listdir(model_dir) if f.endswith((".keras", ".h5"))],
        key=lambda x: (0 if "odir_4class" in x else 1, 0 if x.endswith(".keras") else 1, x),
    )
    for fname in files:
        stem = os.path.splitext(fname)[0]
        fpath = os.path.join(model_dir, fname)
        meta_path = os.path.join(model_dir, f"{stem}_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
        else:
            meta = {
                "dataset_name": "Eye Disease Dataset (4-Class)",
                "architecture": "conv2d-6",
                "img_size": [224, 224],
                "class_names": ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"],
                "test_accuracy": 0.9530,
            }
        registry[stem] = {
            "model": tf.keras.models.load_model(fpath),
            "meta": meta,
            "filename": fname,
        }
    return registry


registry = discover_and_load_models()

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI assisted retinal image screening</div>
  <h1>Eye Disease Detection</h1>
  <p>Upload a retinal image to explore a model prediction across four eye health categories.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Analysis settings")
    st.caption("Choose the trained model used for this image.")

if not registry:
    st.error("No trained models found in `backend/model/`. Add a .keras or .h5 model to continue.")
    st.stop()

with st.sidebar:
    selected_id = st.selectbox(
        "Model",
        options=list(registry.keys()),
        format_func=lambda k: f"{k} · {registry[k]['meta'].get('architecture', 'model')}",
    )
active = registry[selected_id]
meta = active["meta"]
class_names = meta.get("class_names", ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"])
with st.sidebar:
    st.markdown("---")
    st.markdown("**Model details**")
    st.caption(f"Architecture: {meta.get('architecture', 'Not specified')}")
    if meta.get("test_accuracy") is not None:
        st.caption(f"Reported test accuracy: {float(meta['test_accuracy'])*100:.1f}%")
    st.caption("Predictions are for educational demonstration and are not a medical diagnosis.")

left, right = st.columns([1.05, .95], gap="large")
with left:
    st.markdown('<div class="card"><div class="section-label">01 · Add an image</div><h3 style="margin-top:0">Upload retinal image</h3><p class="hint">Choose a clear JPG, PNG, or BMP image to begin.</p></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose an eye image", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed")
    if uploaded_file is None:
        st.markdown('<div class="empty-state">📷 Your image preview will appear here after you choose a file.</div>', unsafe_allow_html=True)
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=uploaded_file.name, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
            image = None

with right:
    st.markdown('<div class="card"><div class="section-label">02 · Review result</div><h3 style="margin-top:0">Model analysis</h3><p class="hint">Run the selected model to see its predicted category and class scores.</p></div>', unsafe_allow_html=True)
    if uploaded_file is not None and image is not None:
        if st.button("✨  Analyze image", type="primary", use_container_width=True):
            with st.spinner("Analyzing..."):
                img_arr = np.array(image)
                img_size = tuple(meta.get("img_size", [224, 224]))
                resized = cv2.resize(img_arr, img_size)
                batch = np.expand_dims(resized, axis=0)

                preds = active["model"].predict(batch, verbose=0)[0]
                pred_idx = int(np.argmax(preds))
                predicted_class = class_names[pred_idx]
                confidence = float(preds[pred_idx])

                badge, color, desc = DISEASE_INFO.get(predicted_class, (predicted_class, "#2563eb", ""))
                st.markdown(f'<div class="result-box"><div class="section-label">Most likely category</div><h2 style="margin:.2rem 0;color:{color}">{badge}</h2><span>{desc}</span></div>', unsafe_allow_html=True)
                st.metric("Model confidence", f"{confidence * 100:.1f}%")
                if desc:
                    st.caption("A model estimate can be wrong; consult an eye care professional for diagnosis or treatment.")
                st.markdown("#### Scores by category")
                for c_name, p_val in sorted(zip(class_names, preds), key=lambda x: float(x[1]), reverse=True):
                    prob = float(p_val)
                    st.write(f"{c_name} · {prob * 100:.1f}%")
                    st.progress(max(0.0, min(prob, 1.0)))
    else:
        st.markdown('<div class="card"><p class="hint">Waiting for an image. Upload one on the left, then start the analysis.</p></div>', unsafe_allow_html=True)

st.markdown('<div class="footer-note">AI assisted screening demo · Not a substitute for professional eye care</div>', unsafe_allow_html=True)
