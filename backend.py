import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import base64
import io
from PIL import Image

app = FastAPI(title="MNIST Digit Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle Keras CNN pré-entraîné
try:
    model = tf.keras.models.load_model("mnist_model_improved.h5")
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

class ImageData(BaseModel):
    # Image encodée en base64 (avec ou sans préfixe data:image/png;base64)
    image: str

def preprocess_image(image_b64: str) -> np.ndarray:
    """
    Décode l'image base64 et la prétraite pour correspondre au format MNIST :
    - Fond noir (0) et tracé blanc (255)
    - Recadrage serré autour du chiffre dessiné
    - Redimensionnement à 20x20 tout en conservant le ratio
    - Centrage au milieu d'un canevas noir de 28x28
    """
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]

    image_bytes = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    # Aplatir la transparence sur un fond noir (le canevas dessiné)
    background = Image.new("RGBA", image.size, (0, 0, 0, 255))
    background.paste(image, mask=image.split()[3])
    image = background.convert("L")  # passage en niveaux de gris

    arr = np.array(image).astype("float32")
    
    # Éliminer le bruit résiduel
    arr[arr < 50] = 0

    # Trouver la boîte englobante du tracé
    rows = np.any(arr > 0, axis=1)
    cols = np.any(arr > 0, axis=0)

    if not rows.any() or not cols.any():
        # Si rien n'est dessiné, retourner une image noire
        return np.zeros((1, 28, 28, 1), dtype="float32")

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Rogner autour du chiffre
    cropped = arr[rmin:rmax+1, cmin:cmax+1]

    # Redimensionner dans une boîte de 20x20 en gardant le ratio
    h, w = cropped.shape
    if h > w:
        new_h, new_w = 20, max(1, int(20 * w / h))
    else:
        new_h, new_w = max(1, int(20 * h / w)), 20

    pil_crop = Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.array(pil_crop)

    # Placer au centre d'un canevas noir de 28x28
    canvas = np.zeros((28, 28), dtype="float32")
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized

    # Normalisation [0, 1]
    canvas = canvas / 255.0

    return canvas.reshape(1, 28, 28, 1)

@app.get("/")
def index():
    return {"status": "online", "model_loaded": model is not None}

@app.post("/predict")
def predict_digit(data: ImageData):
    if model is None:
        return {"error": "Model not loaded on backend"}
    
    arr = preprocess_image(data.image)
    predictions = model.predict(arr)[0]
    digit = int(np.argmax(predictions))
    confidence = float(predictions[digit])

    # Top-3 predictions
    top3_idx = np.argsort(predictions)[::-1][:3]
    top3 = [
        {"digit": int(i), "probability": float(predictions[i])}
        for i in top3_idx
    ]

    return {
        "digit": digit,
        "confidence": confidence,
        "top3": top3,
        "percent": predictions.tolist()
    }
