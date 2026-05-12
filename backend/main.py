import os
import json
import uuid
from pathlib import Path
from datetime import datetime
import requests

import torch
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from twilio.rest import Client
from dotenv import load_dotenv
app = FastAPI()

# -----------------------------
# Load .env
# -----------------------------
load_dotenv()

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_CSV = BASE_DIR.parent / "dataset" / "labels" / "dataset.csv"
MODEL_PATH = BASE_DIR.parent / "models" / "resnet50_best.pth"
FARMERS_FILE = BASE_DIR / "farmers.json"
HISTORY_FILE = BASE_DIR / "history.json"

# -----------------------------
# Twilio credentials
# -----------------------------
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH = os.getenv("TWILIO_AUTH")
TWILIO_PHONE = os.getenv("TWILIO_PHONE")

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Helpers
# -----------------------------
def load_json(file):
    if not file.exists():
        save_json(file, [])
        return []
    try:
        with open(file, "r") as f:
            content = f.read().strip()
            if content:
                return json.loads(content)
    except json.JSONDecodeError:
        print(f"⚠️ Warning: {file} is not valid JSON. Returning empty list.")
    return []

def save_json(file, data):
    with open(file, "w") as f:
        json.dump(data, f, indent=2)

farmers = load_json(FARMERS_FILE)
history = load_json(HISTORY_FILE)

# -----------------------------
# Load dataset labels
# -----------------------------
df = pd.read_csv(DATASET_CSV)
classes = sorted(df["pest"].unique())
idx_to_class = {i: cls for i, cls in enumerate(classes)}

# pest -> crop mapping
pest_to_crop = {}
for _, row in df.iterrows():
    if row["pest"] not in pest_to_crop:
        pest_to_crop[row["pest"]] = row["crop"]

# -----------------------------
# Model & Transform
# -----------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_model(num_classes):
    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

model = load_model(len(classes))

def predict_image(img_path, idx_to_class, pest_to_crop):
    image = Image.open(img_path).convert("RGB")
    image = data_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    predicted_class = idx_to_class[pred_idx.item()]
    pest = predicted_class
    crop = pest_to_crop.get(pest, "Unknown")

    return crop, pest, conf.item()

# -----------------------------
# Geocoding Helper
# -----------------------------
def get_lat_lng(location_name):
    """Fetch lat/lng for a location in Andhra Pradesh using OpenStreetMap."""
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": f"{location_name}, Andhra Pradesh, India",
        "format": "json",
        "limit": 1
    }
    try:
        response = requests.get(url, params=params, headers={"User-Agent":"Agriscan"})
        data = response.json()
        if data:
            lat = float(data[0]["lat"])
            lng = float(data[0]["lon"])
            return lat, lng
    except Exception as e:
        print(f"⚠️ Geocoding failed for {location_name}: {e}")
    return 15.9129, 79.7400  # default AP center

# -----------------------------
# API Routes
# -----------------------------
@app.post("/register_farmer")
async def register_farmer(name: str = Form(...), phone: str = Form(...), location: str = Form(...)):
    farmer_id = str(uuid.uuid4())[:8]
    farmer = {"id": farmer_id, "name": name, "phone": phone, "location": location}
    farmers.append(farmer)
    save_json(FARMERS_FILE, farmers)
    return {"message": "Farmer registered successfully", "farmer_id": farmer_id}

@app.post("/predict")
async def predict(farmer_id: str = Form(...), file: UploadFile = None):
    if not file:
        return {"error": "No file uploaded"}

    img_path = BASE_DIR / file.filename
    with open(img_path, "wb") as f:
        f.write(await file.read())

    crop, pest, confidence = predict_image(img_path, idx_to_class, pest_to_crop)

    current_farmer = next((f for f in farmers if f["id"] == farmer_id), None)
    if not current_farmer:
        return {"error": "Farmer not found"}

    # Collect farmers in same location (including history)
    location_farmers = {f["id"]: f for f in farmers if f["location"] == current_farmer["location"]}
    for record in history:
        if record["location"] == current_farmer["location"]:
            if record["farmer_id"] not in location_farmers:
                location_farmers[record["farmer_id"]] = {
                    "id": record["farmer_id"],
                    "phone": record.get("phone", None),
                    "location": record["location"]
                }

    # Send SMS to all farmers in location
    sms_statuses = {}
    if all([TWILIO_SID, TWILIO_AUTH, TWILIO_PHONE]):
        client = Client(TWILIO_SID, TWILIO_AUTH)
        for fid, f in location_farmers.items():
            if "phone" not in f or not f["phone"]:
                continue
            try:
                client.messages.create(
                    body=f"🚨 Alert! {pest} detected on {crop} at {f['location']} (Confidence: {confidence*100:.1f}%). Take precautions!",
                    from_=TWILIO_PHONE,
                    to=f["phone"]
                )
                sms_statuses[fid] = True
            except Exception as e:
                sms_statuses[fid] = False
                print(f"⚠️ SMS sending failed to {f['phone']}: {e}")

    # Record for current detection
    record = {
        "farmer_id": farmer_id,
        "crop": crop,
        "pest": pest,
        "confidence": confidence,
        "location": current_farmer["location"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sms_sent": sms_statuses.get(farmer_id, False)
    }
    # add coords
    record["lat"], record["lng"] = get_lat_lng(record["location"])
    history.append(record)
    save_json(HISTORY_FILE, history)

    return {
        "crop": crop,
        "pest": pest,
        "confidence": confidence,
        "sms_sent_to_current_farmer": sms_statuses.get(farmer_id, False),
        "sms_sent_to_all_in_location": sms_statuses
    }

@app.get("/history")
async def get_history():
    return history

# -----------------------------
# Additional API Routes
# -----------------------------
@app.get("/crop_info")
async def crop_info(crop: str):
    df = pd.read_csv(DATASET_CSV)
    pests = df[df["crop"] == crop]["pest"].value_counts().to_dict()
    return {"crop": crop, "pests": pests}

@app.get("/farmer_details")
async def farmer_details(farmer_id: str):
    records = [r for r in history if r["farmer_id"] == farmer_id]
    return records

@app.get("/history_with_coords")
async def history_with_coords():
    enriched = []
    for record in history:
        if "lat" not in record or "lng" not in record:
            record["lat"], record["lng"] = get_lat_lng(record["location"])
        enriched.append(record)
    return enriched

@app.get("/dataset")
def get_dataset():
    with open(r"E:\Project Agriscan\dataset\labels\dataset.csv", "r", encoding="utf-8") as f:
        data = f.read()
    return PlainTextResponse(data)