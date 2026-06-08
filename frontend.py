import streamlit as st
import requests
import base64
import numpy as np
from PIL import Image
import io
import os

st.set_page_config(
    page_title="MNIST Digit Recognizer", 
    page_icon="✏️", 
    layout="centered"
)

# Essayer d'importer le canvas de dessin
try:
    from streamlit_drawable_canvas import st_canvas
except ModuleNotFoundError:
    st.error("Missing dependency: 'streamlit-drawable-canvas'. Please add it to requirements.txt.")
    st.stop()

# Résolution de l'URL du Backend (secrets, variable d'env, ou local par défaut)
def resolve_backend_url() -> str:
    secret_url = None
    try:
        secret_url = st.secrets.get("BACKEND_URL")
    except Exception:
        pass
    env_url = os.getenv("BACKEND_URL")
    return (secret_url or env_url or "Standalone (Local Model)").rstrip("/")

if "backend_url" not in st.session_state:
    st.session_state.backend_url = resolve_backend_url()

# Chargement local du modèle (mis en cache pour éviter la lenteur de rechargement)
@st.cache_resource
def load_local_model():
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model("mnist_model_improved.h5")
        return model
    except Exception as e:
        st.sidebar.error(f"Could not load local model for standalone: {e}")
        return None

# Prétraitement local identique au backend
def local_preprocess(image_bytes_data) -> np.ndarray:
    image = Image.fromarray(image_bytes_data.astype(np.uint8), mode="RGBA")
    background = Image.new("RGBA", image.size, (0, 0, 0, 255))
    background.paste(image, mask=image.split()[3])
    image = background.convert("L")
    arr = np.array(image).astype("float32")
    arr[arr < 50] = 0
    rows = np.any(arr > 0, axis=1)
    cols = np.any(arr > 0, axis=0)
    if not rows.any() or not cols.any():
        return np.zeros((1, 28, 28, 1), dtype="float32")
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = arr[rmin:rmax+1, cmin:cmax+1]
    h, w = cropped.shape
    if h > w:
        new_h, new_w = 20, max(1, int(20 * w / h))
    else:
        new_h, new_w = max(1, int(20 * h / w)), 20
    pil_crop = Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.array(pil_crop)
    canvas = np.zeros((28, 28), dtype="float32")
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    canvas = canvas / 255.0
    return canvas.reshape(1, 28, 28, 1)

# Interface utilisateur
st.title("✏️ MNIST Handwritten Digit Predictor")
st.markdown("Draw a digit (0–9) on the canvas, then click **Predict**.")

# Barre latérale
st.sidebar.header("⚙️ Configuration")
mode = st.sidebar.selectbox(
    "Execution Mode", 
    ["Standalone (Local Model)", "FastAPI Backend API"],
    index=0 if st.session_state.backend_url == "Standalone (Local Model)" else 1
)

backend_input = "Standalone (Local Model)"
if mode == "FastAPI Backend API":
    backend_input = st.sidebar.text_input(
        "Backend URL", 
        value=st.session_state.backend_url if st.session_state.backend_url != "Standalone (Local Model)" else "http://127.0.0.1:8000"
    )
st.session_state.backend_url = backend_input

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Architecture Info")
st.sidebar.info("""
**Improved CNN Model:**
- 2 Convolutional Blocks
- Batch Normalization
- Dropout (25% & 50%)
- Bounding-Box Centering Preprocessing
**Expected Accuracy:** 99.2%
""")

# Dessin sur le canevas
canvas_result = st_canvas(
    fill_color="rgba(255, 165, 0, 0.3)",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

predict_btn = st.button("🔍 Predict Digit", use_container_width=True)

if predict_btn:
    if canvas_result.image_data is None:
        st.warning("Draw a digit first.")
    else:
        with st.spinner("Classifying..."):
            if mode == "Standalone (Local Model)":
                # Exécution locale directe
                local_model = load_local_model()
                if local_model is None:
                    st.error("Could not load Keras model locally. Switch to API mode or check if mnist_model_improved.h5 is in the app root.")
                else:
                    preprocessed_arr = local_preprocess(canvas_result.image_data)
                    predictions = local_model.predict(preprocessed_arr)[0]
                    digit = int(np.argmax(predictions))
                    confidence = float(predictions[digit])
                    top3_idx = np.argsort(predictions)[::-1][:3]
                    top3 = [
                        {"digit": int(i), "probability": float(predictions[i])}
                        for i in top3_idx
                    ]
                    
                    st.success(f"## 🎯 Predicted digit: **{digit}**")
                    st.metric("Confidence", f"{confidence * 100:.1f}%")
                    
                    st.subheader("📊 Probabilities")
                    for item in top3:
                        col_dig, col_bar = st.columns([1, 6])
                        col_dig.write(f"**{item['digit']}**")
                        col_bar.progress(item['probability'], text=f"{item['probability']*100:.1f}%")
            else:
                # Exécution via API FastAPI
                img_array = canvas_result.image_data.astype(np.uint8)
                pil_image = Image.fromarray(img_array, mode="RGBA")
                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                try:
                    res = requests.post(
                        f"{st.session_state.backend_url}/predict",
                        json={"image": img_b64},
                        timeout=8
                    )
                    res.raise_for_status()
                    result = res.json()
                    
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        digit = result["digit"]
                        confidence = result["confidence"]
                        top3 = result["top3"]
                        
                        st.success(f"## 🎯 Predicted digit: **{digit}**")
                        st.metric("Confidence", f"{confidence * 100:.1f}%")
                        
                        st.subheader("📊 Probabilities")
                        for item in top3:
                            col_dig, col_bar = st.columns([1, 6])
                            col_dig.write(f"**{item['digit']}**")
                            col_bar.progress(item['probability'], text=f"{item['probability']*100:.1f}%")
                except Exception as e:
                    st.error(f"Could not connect to FastAPI backend at {st.session_state.backend_url} : {e}")

st.markdown("---")
st.caption("Backend: FastAPI | Frontend: Streamlit | Deploy on Streamlit Cloud using the Standalone mode.")
