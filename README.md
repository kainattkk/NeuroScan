# NeuroScan — Brain Tumor MRI Classification
**Group:** Abdul Rehman Antall (23L-0605) | Kainat Asghar (23L-0687)  
**Course:** Machine Learning · FAST-NUCES, Lahore

---

## Project Structure
```
project/
├── backend/
│   ├── app.py               ← Flask API server
│   ├── requirements.txt
│   └── brain_tumor_final.keras   ← YOUR trained model (copy from Drive)
└── frontend/
    └── index.html           ← Single-file frontend (open in browser)
```

---

## Setup & Run

### 1. Copy your trained model
Copy `brain_tumor_final.keras` (or `best_model.keras`) from Google Drive into the `backend/` folder.

### 2. Install Python dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 3. Start the Flask backend
```bash
python app.py
```
You should see:
```
⏳ Loading model from brain_tumor_final.keras …
✅ Model loaded successfully.
 * Running on http://0.0.0.0:5000
```

### 4. Open the frontend
Simply open `frontend/index.html` in your browser — no build step needed.

---

## API Reference

### `GET /health`
Returns model status.
```json
{
  "status": "ok",
  "model_loaded": true,
  "classes": ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
}
```

### `POST /predict`
Upload an MRI image for classification.

**Request:** `multipart/form-data` with field `file` (PNG/JPG/BMP/TIFF)

**Response:**
```json
{
  "prediction": {
    "class": "glioma",
    "label": "Glioma",
    "confidence": 0.9842,
    "percentage": 98.42,
    "description": "...",
    "severity": "high",
    "color": "#ef4444"
  },
  "all_probabilities": [...],
  "image_preview": "data:image/jpeg;base64,..."
}
```

---

## Model Details
- **Architecture:** EfficientNetB0 (ImageNet pretrained) + custom classification head
- **Training:** Phase A (frozen base) → Phase B (fine-tuned top layers)
- **Input:** 224 × 224 RGB images, normalised to [0, 1]
- **Classes:** Glioma · Meningioma · No Tumor · Pituitary
- **Dataset:** 7,200 training + 1,600 test MRI images

---

⚠️ **Disclaimer:** For academic/research use only. Not a certified medical device.
