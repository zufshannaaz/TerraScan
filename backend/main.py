pythn# backend/main.py

import os
import io
import json
import numpy as np
import requests
from fastapi import FastAPI, Request, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import random
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

MODEL_PATH = os.path.join(BASE_DIR, "soil_cnn_model_patched.h5")

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATE_DIR)

# Load CNN model
try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded")
except Exception as e:
    print("❌ Model failed to load:", e)
    model = None

# 9 fixed soil names (matching your folders)
soil_classes = [
    "Alluvial Soil",
    "Black Soil",
    "Lateritic Gravelly Soil",
    "Lateritic Soil",
    "Red Gravelly Soil",
    "Red Loamy Soil",
    "Red Sandy Loam",
    "Red Sandy Soil",
    "Red Soil"
]

def reverse_geocode(lat, lon):
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lon}&zoom=12&addressdetails=1"
        r = requests.get(url, headers={"User-Agent": "TerraScan/1.0"}, timeout=5)
        data = r.json()
        addr = data.get("address", {})

        # Possible taluk fields
        taluk = (
            addr.get("suburb") or
            addr.get("village") or
            addr.get("town") or
            addr.get("municipality") or
            addr.get("county") or
            addr.get("region") or
            addr.get("state_district") or
            "Unknown Taluk"
        )

        # District fields
        district = (
            addr.get("district") or
            addr.get("city") or
            addr.get("county") or
            addr.get("state_district") or
            "Unknown District"
        )

        # Kannada → English conversion
        district_map = {
            "ಬೆಂಗಳೂರು ಉತ್ತರ": "Bangalore North",
            "ಬೆಂಗಳೂರು ದಕ್ಷಿಣ": "Bangalore South",
            "ಬೆಂಗಳೂರು ಗ್ರಾಮಾಂತರ": "Bangalore Rural",
            "ಬೆಂಗಳೂರು": "Bangalore",
            "ಮೈಸೂರು": "Mysuru",
            "ಉಡುಪಿ": "Udupi",
            "ಚಿಕ್ಕಮಗಳೂರು": "Chikkamagaluru",
            # Add more if needed
        }
        district = district_map.get(district, district)

        return taluk, district

    except Exception:
        return "Unknown Taluk", "Unknown District"


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/predict_page", response_class=HTMLResponse)
async def predict_page(request: Request):
    return templates.TemplateResponse("predict.html", {"request": request})


@app.get("/results_page", response_class=HTMLResponse)
async def results_page(request: Request):
    return templates.TemplateResponse("results.html", {"request": request})


@app.post("/predict")
async def predict(file: UploadFile, lat: float = Form(None), lon: float = Form(None)):
    try:
        if model is None:
            return JSONResponse({"error": "Model not loaded"}, status_code=500)

        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # Auto detect model input size
        h, w = model.input_shape[1], model.input_shape[2]
        img = img.resize((w, h))

        arr = image.img_to_array(img)
        arr = np.expand_dims(arr, 0) / 255.0

        preds = model.predict(arr)
        pred_idx = int(np.argmax(preds))
        confidence = float(np.max(preds))

        soil_type = soil_classes[pred_idx]

        # Random parameters (replace with regression later)
        N = round(random.uniform(30, 80), 2)
        P = round(random.uniform(15, 60), 2)
        K = round(random.uniform(40, 100), 2)
        OC = round(random.uniform(0.8, 2.5), 2)
        pH = round(random.uniform(5.0, 8.5), 2)

        taluk, district = reverse_geocode(lat, lon)

        IDEAL = {"N": 60, "P": 50, "K": 80, "OC": 1.5, "pH_low": 6, "pH_high": 7.5}
        suggestions = []

        if N < IDEAL["N"]: suggestions.append("Increase nitrogen using urea or compost.")
        if P < IDEAL["P"]: suggestions.append("Apply DAP or SSP fertilizers.")
        if K < IDEAL["K"]: suggestions.append("Use potash (MOP) fertilizers.")
        if OC < IDEAL["OC"]: suggestions.append("Add organic manure to improve organic carbon.")
        if pH < IDEAL["pH_low"]: suggestions.append("Apply lime to reduce acidity.")
        if pH > IDEAL["pH_high"]: suggestions.append("Use gypsum to reduce alkalinity.")

        if not suggestions:
            suggestions.append("Soil parameters look good. No action needed!")

        result = {
            "soil_type": soil_type,
            "confidence": confidence,
            "N": N,
            "P": P,
            "K": K,
            "OC": OC,
            "pH": pH,
            "taluk": taluk,
            "district": district,
            "lat": lat,
            "lon": lon,
            "suggestions": suggestions
        }

        return JSONResponse(result)

    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": "Internal Server Error"}, status_code=500)
