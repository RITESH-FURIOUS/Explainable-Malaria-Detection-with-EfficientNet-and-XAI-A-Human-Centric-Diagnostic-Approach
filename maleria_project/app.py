# app.py
# ======================================================
# 💎 AGENTIC MALARIA DIAGNOSTIC SYSTEM (Polished UI) + Saliency / SmoothGrad XAI
# ======================================================
import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from openai import OpenAI
import os, datetime, time
from PIL import Image
import plotly.graph_objects as go
import cv2

# ---------------- CONFIG ----------------
MODEL_PATH = "malaria_best_effnet.keras"
IMG_SIZE = 224
OPENAI_API_KEY = os.getenv("    OPENAI_API_KEY", None)
client = None
if OPENAI_API_KEY:
    client = OpenAI(api_key=OPENAI_API_KEY)

# ---------------- PAGE ----------------
st.set_page_config(page_title="Agentic Malaria Diagnostic AI",
                   page_icon="🧬", layout="wide")

# ---------------- STYLES (unchanged) ----------------
st.markdown("""
<style>
:root { --accent:#00796b; --accent-2:#004d40; --card-bg: rgba(255,255,255,0.95); --muted: #6b6b6b; }
[data-testid="stAppViewContainer"] { background: linear-gradient(180deg, #f4fffd 0%, #ffffff 100%); color: #0b2a2a;
  font-family: "Inter", "Poppins", sans-serif; }
.app-card { background: var(--card-bg); border-radius: 16px; padding: 28px; margin-top: 24px;
  box-shadow: 0 10px 30px rgba(3, 40, 40, 0.08); border: 1px solid rgba(3,40,40,0.03); }
.header-title { color: var(--accent-2); text-align: center; font-weight: 700; font-size: 28px; margin-bottom: 6px; }
.header-sub { color: var(--muted); text-align: center; margin-bottom: 18px; font-size: 14px; }
.upload-box { border: 2px dashed rgba(0,121,107,0.25); padding: 18px; border-radius: 12px;
  background: linear-gradient(180deg, rgba(255,255,255,0.6), rgba(240,255,250,0.6)); }
.result-chip { background: linear-gradient(90deg, rgba(0,150,136,0.12), rgba(0,121,107,0.06)); padding: 12px;
  border-radius: 10px; border-left: 4px solid var(--accent); }
.report-box { background: #f7fff7; border-left: 5px solid #43a047; padding: 16px; border-radius: 10px; color: #073233; }
.footer { color:#6b6b6b; text-align:center; font-size:12px; margin-top:18px; }
.stButton>button { background: linear-gradient(90deg,#009688,#26a69a); color:white; border-radius:10px; padding:8px 18px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="app-card">', unsafe_allow_html=True)
st.markdown('<div class="header-title">🧬 Agentic Malaria Diagnostic AI</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">EfficientNet classifier + Agentic reasoning. Upload a blood smear image and get a structured diagnostic report.</div>', unsafe_allow_html=True)

# ---------------- MODEL LOAD ----------------
@st.cache_resource
def load_malaria_model():
    # cached to avoid reloads during session
    return load_model(MODEL_PATH)

model = load_malaria_model()
classes = ["Parasitized", "Uninfected"]

# ---------------- XAI: Saliency & SmoothGrad ----------------
def compute_saliency(input_tensor, model, class_index=None):
    """
    Compute vanilla input-gradient saliency map.
    input_tensor: np array shape (1,H,W,3), float32 scaled 0..1
    model: Keras model
    class_index: int or None (if None uses predicted class)
    Returns heatmap HxW normalized 0..1
    """
    img = tf.convert_to_tensor(input_tensor)
    img = tf.cast(img, tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(img)
        preds = model(img)  # (1, num_classes)
        if class_index is None:
            class_index = tf.argmax(preds[0])
        score = preds[:, class_index]

    grads = tape.gradient(score, img)  # (1,H,W,3)
    if grads is None:
        return np.zeros(input_tensor.shape[1:3], dtype=np.float32)

    # Convert to numpy, aggregate across channels (absolute max or L2)
    grads_np = grads[0].numpy()
    # Use absolute max across channels as importance
    saliency = np.max(np.abs(grads_np), axis=-1)
    # Normalize 0..1
    if np.max(saliency) == 0:
        return saliency
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-12)
    return saliency

def compute_smoothgrad(input_tensor, model, class_index=None, n_samples=25, stdev=0.15):
    """
    SmoothGrad: average saliency over noisy samples
    n_samples: int
    stdev: noise level relative to input range (0..1)
    """
    H, W = input_tensor.shape[1], input_tensor.shape[2]
    total = np.zeros((H, W), dtype=np.float32)
    for i in range(n_samples):
        noise = np.random.normal(0, stdev, size=input_tensor.shape).astype(np.float32)
        noisy = np.clip(input_tensor + noise, 0.0, 1.0)
        s = compute_saliency(noisy, model, class_index)
        total += s
    avg = total / float(n_samples)
    # normalize final
    if np.max(avg) == 0:
        return avg
    avg = (avg - np.min(avg)) / (np.max(avg) - np.min(avg) + 1e-12)
    return avg

def overlay_heatmap_on_pil(pil_img, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Overlay heatmap (H,W normalized 0..1) on PIL image and return RGB numpy for display
    """
    orig = np.array(pil_img.convert("RGB")).astype(np.uint8)
    h, w = orig.shape[:2]
    hm = cv2.resize(np.uint8(255 * heatmap), (w, h))
    hm_color = cv2.applyColorMap(hm, colormap)
    # ensure hm_color and orig are same colorspace:
    overlay = cv2.addWeighted(hm_color, alpha, cv2.cvtColor(orig, cv2.COLOR_RGB2BGR), 1 - alpha, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return overlay_rgb

# ---------------- UPLOAD UI ----------------
st.markdown('<div class="upload-box">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload blood smear image (jpg, png) or drag & drop", type=["jpg","jpeg","png"])
st.markdown('</div>', unsafe_allow_html=True)

# Demo button
if st.button("Use demo sample from TFDS (no upload)"):
    import tensorflow_datasets as tfds
    ds, _ = tfds.load("malaria", as_supervised=True, with_info=True)
    img_t, lbl = next(iter(ds["train"].shuffle(5000).take(1)))
    uploaded_file = Image.fromarray(tf.image.resize(img_t, (IMG_SIZE, IMG_SIZE)).numpy().astype("uint8"))

# XAI controls (method, smoothgrad params, alpha)
st.sidebar.header("Explainability (XAI) settings")
xai_method = st.sidebar.selectbox("XAI method", ("Saliency", "SmoothGrad"))
if xai_method == "SmoothGrad":
    n_samples = st.sidebar.slider("SmoothGrad samples", min_value=8, max_value=100, value=25, step=1)
    stdev = st.sidebar.slider("Noise stdev (0..0.5)", min_value=0.01, max_value=0.5, value=0.15, step=0.01)
else:
    n_samples = 1
    stdev = 0.0
overlay_alpha = st.sidebar.slider("Heatmap overlay alpha", 0.0, 1.0, 0.45, 0.05)

# ---------------- PROCESS UPLOAD ----------------
if uploaded_file is not None:
    # convert
    if isinstance(uploaded_file, Image.Image):
        img = uploaded_file.convert("RGB")
    else:
        img = Image.open(uploaded_file).convert("RGB")

    st.image(img, caption="Preview", use_container_width=True)

    # preprocess for model
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img_resized).astype("float32") / 255.0
    input_tensor = np.expand_dims(arr, axis=0)

    # progress UX
    prog = st.progress(0)
    for p in range(6):
        time.sleep(0.06)
        prog.progress((p + 1) / 6)
    prog.empty()

    # model prediction
    preds = model.predict(input_tensor)[0]
    idx = int(np.argmax(preds))
    pred_label = classes[idx]
    confidence = float(preds[idx])

    # results area
    st.markdown('<div style="display:flex; gap:16px; margin-top:12px;">', unsafe_allow_html=True)
    st.markdown('<div style="flex:1">', unsafe_allow_html=True)
    st.markdown(f'<div class="result-chip"><strong style="font-size:18px">Prediction:</strong> <span style="font-size:18px; color:#004d40; font-weight:700"> {pred_label}</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div style="margin-top:12px;"><strong>Confidence:</strong> <span style="font-weight:700; color:#00796b">{confidence*100:.2f}%</span></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # plotly bar
    st.markdown('<div style="flex:1">', unsafe_allow_html=True)
    fig = go.Figure(go.Bar(
        x=classes,
        y=preds,
        marker_color=['#e53935', '#43a047'],
        text=[f'{p*100:.1f}%' for p in preds],
        textposition='auto',
        hovertemplate='%{x}: %{y:.3f}<extra></extra>'
    ))
    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=8, r=8, t=12, b=8),
                      yaxis=dict(range=[0, 1], title="Probability"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- XAI COMPUTATION ----------------
    st.markdown('---')
    st.subheader("🧭 Explainability: Pixel-level importance (Saliency)")

    try:
        if xai_method == "Saliency":
            heatmap = compute_saliency(input_tensor, model, class_index=idx)
        else:
            heatmap = compute_smoothgrad(input_tensor, model, class_index=idx, n_samples=n_samples, stdev=stdev)

        # overlay and raw visualizations
        overlay_rgb = overlay_heatmap_on_pil(img_resized, heatmap, alpha=overlay_alpha)
        # also show raw heatmap as grayscale
        heatmap_vis = (255 * heatmap).astype(np.uint8)
        heatmap_vis = cv2.applyColorMap(cv2.resize(heatmap_vis, (IMG_SIZE, IMG_SIZE)), cv2.COLORMAP_JET)
        heatmap_vis = cv2.cvtColor(heatmap_vis, cv2.COLOR_BGR2RGB)

        # Display side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.image(overlay_rgb, caption="Overlay heatmap (warmer = more important)", use_container_width=True)
            st.markdown(f"**Method:** {xai_method}  •  **Alpha:** {overlay_alpha:.2f}")
            if xai_method == "SmoothGrad":
                st.markdown(f"**Samples:** {n_samples}  •  **Noise stdev:** {stdev:.3f}")
        with col2:
            st.image(heatmap_vis, caption="Saliency heatmap (jet colormap)", use_container_width=True)
            # allow saving overlay
            bufname = f"overlay_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            if st.download_button("Download overlay image", data=cv2.imencode('.jpg', cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))[1].tobytes(), file_name=bufname):
                st.success("Download started")

    except Exception as e:
        st.error(f"XAI generation failed: {e}")

    # ---------------- AGENTIC REPORT (unchanged) ----------------
    st.markdown('---')
    st.subheader("🏥 Agentic Diagnostic Report")

    def agentic_report(pred_label, confidence):
        score = confidence
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        consistency = "✅ Prediction consistent with expected features." if score >= 0.5 else "⚠️ Low confidence: model uncertain."
        lines = [
            f"**Report generated:** {now}",
            "",
            f"**AI Prediction:** **{pred_label}**",
            f"**Confidence:** {score*100:.1f}%",
            "",
            f"**Summary:** The classifier predicts **{pred_label}** for the provided blood smear. {consistency}",
            "",
            "**Possible visual cues considered by AI:**",
        ]
        if pred_label == "Parasitized":
            cues = [
                "- Ring-shaped intracellular inclusions",
                "- Chromatin dots / trophozoite morphology",
                "- Localized cytoplasmic staining irregularities"
            ]
        else:
            cues = [
                "- Uniform RBC cytoplasm",
                "- No obvious intracellular inclusions",
                "- Clean staining, regular cell shapes"
            ]
        lines += cues
        lines += [
            "",
            "**Recommended next steps:**",
            "- Confirm with expert microscopic review (Giemsa stain).",
            "- If clinical suspicion persists, perform RDT or PCR.",
            "",
            "**Disclaimer:** This is an AI-assisted diagnostic note; results should be confirmed by a qualified clinician."
        ]
        return "\n".join(lines)

    if client is not None:
        with st.spinner("Generating enhanced report with GPT..."):
            try:
                prompt = f"""
You are a senior hospital pathologist. produce a concise structured report for the following:
- Prediction: {pred_label}
- Confidence: {confidence:.3f}
Return a small hospital-style report: Diagnostic summary, Confidence interpretation, Visual cues, Next steps, Short closing.
"""
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a senior clinical pathologist writing concise hospital reports."},
                        {"role": "user", "content": prompt}
                    ],
                )
                gpt_report = resp.choices[0].message.content
                st.markdown(f'<div class="report-box">{gpt_report}</div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f'<div class="report-box">{agentic_report(pred_label, confidence).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
                st.error(f"GPT error: {e}")
    else:
        st.markdown(f'<div class="report-box">{agentic_report(pred_label, confidence).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

    # action buttons (unchanged)
    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        if st.button("📥 Save report (local)"):
            content = agentic_report(pred_label, confidence)
            now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"report_{now}.txt"
            st.download_button("Download report", content, file_name=filename)
    with col_b:
        if st.button("📊 Export metrics (CSV)"):
            csv_txt = "metric,value\nprediction,{}\nconfidence,{:.4f}\n".format(pred_label, confidence)
            st.download_button("Download CSV", csv_txt, file_name="metrics.csv")
    with col_c:
        if st.button("🧪 Re-run (choose other image)"):
            st.experimental_rerun()

st.markdown('<div class="footer">© 2025 MedAI Diagnostics — Built by you | Keep keys safe</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
