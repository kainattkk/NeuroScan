"""
Brain Tumor MRI Classification — Flask Backend
Group: Abdul Rehman Antall (23L-0605) | Kainat Asghar (23L-0687)

Run:
    pip install flask flask-cors tensorflow pillow numpy
    python app.py

The trained model file (brain_tumor_final.keras or best_model.keras)
must be in the same directory as this script, OR set MODEL_PATH env var.
"""

import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ── TensorFlow / Keras ────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)
CORS(app)   # allow requests from the frontend (any origin during development)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)          # EfficientNetB0 input size
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
LABEL_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Short clinical descriptions returned alongside each prediction
CLASS_INFO = {
    'glioma': {
        'description': 'A tumor that originates in the glial cells of the brain or spine. '
                       'Gliomas are the most common primary brain tumors.',
        'severity': 'high',
        'color': '#ef4444'
    },
    'meningioma': {
        'description': 'A tumor that arises from the meninges — the membranes surrounding '
                       'the brain and spinal cord. Usually benign but requires monitoring.',
        'severity': 'medium',
        'color': '#f97316'
    },
    'notumor': {
        'description': 'No detectable tumor found in the MRI scan. '
                       'Always consult a medical professional for a confirmed diagnosis.',
        'severity': 'none',
        'color': '#22c55e'
    },
    'pituitary': {
        'description': 'A tumor located at the pituitary gland, which controls many '
                       'hormonal functions. Often treatable with surgery or radiation.',
        'severity': 'medium',
        'color': '#a855f7'
    }
}

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get('MODEL_PATH', 'brain_tumor_final.keras')
# Fall back to best_model.keras if primary file not found
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = 'best_model.keras'

model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  Model file not found at: {MODEL_PATH}")
        print("   Place brain_tumor_final.keras (or best_model.keras) next to app.py")
        return
    print(f"⏳ Loading model from {MODEL_PATH} …")
    model = keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully.")

# ── Image preprocessing ───────────────────────────────────────────────────────
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """Read raw image bytes → normalised (1, 224, 224, 3) float32 array."""
    img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)  # scale to [0, 1]
    return np.expand_dims(arr, axis=0)               # add batch dim

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'classes': LABEL_NAMES
    })


@app.route('/predict', methods=['POST'])
def predict():
    # ── Validate request ──────────────────────────────────────────────────────
    if model is None:
        return jsonify({'error': 'Model not loaded. Check server logs.'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file field in request. Send multipart/form-data with key "file".'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename.'}), 400

    allowed = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': f'Unsupported file type: {ext}. Allowed: {allowed}'}), 415

    # ── Run inference ─────────────────────────────────────────────────────────
    try:
        raw_bytes = file.read()
        x = preprocess_image(raw_bytes)
        probs = model.predict(x, verbose=0)[0]          # shape: (4,)
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

    # ── Build response ────────────────────────────────────────────────────────
    pred_idx   = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    pred_label = LABEL_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    all_probs = [
        {
            'class':      CLASS_NAMES[i],
            'label':      LABEL_NAMES[i],
            'probability': float(probs[i]),
            'percentage':  round(float(probs[i]) * 100, 2),
            'color':      CLASS_INFO[CLASS_NAMES[i]]['color']
        }
        for i in range(len(CLASS_NAMES))
    ]
    # Sort descending by probability for display
    all_probs.sort(key=lambda d: d['probability'], reverse=True)

    # Encode uploaded image as base64 so frontend can display it without a
    # second round-trip (keeps everything in one response)
    img_b64 = base64.b64encode(raw_bytes).decode('utf-8')
    img_mime = f'image/{ext if ext != "jpg" else "jpeg"}'

    return jsonify({
        'prediction': {
            'class':       pred_class,
            'label':       pred_label,
            'confidence':  confidence,
            'percentage':  round(confidence * 100, 2),
            'description': CLASS_INFO[pred_class]['description'],
            'severity':    CLASS_INFO[pred_class]['severity'],
            'color':       CLASS_INFO[pred_class]['color']
        },
        'all_probabilities': all_probs,
        'image_preview': f'data:{img_mime};base64,{img_b64}'
    })


# ── Entry-point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
