#!/usr/bin/env python3
import sys
from pathlib import Path
import torch
from torchvision import models, transforms
from PIL import Image
import pandas as pd

# -----------------------------
# Paths & Setup
# -----------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
BEST_MODEL = MODELS_DIR / "resnet50_best.pth"
RESULTS_CSV = MODELS_DIR / "inference_results.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Data Transform (same as training val/test)
# -----------------------------
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Load Model
# -----------------------------
def load_model(num_classes):
    model = models.resnet50(weights=None)  # we will load our own weights
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, num_classes)
    model.load_state_dict(torch.load(BEST_MODEL, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

# -----------------------------
# Inference Function
# -----------------------------
def predict_image(model, img_path, idx_to_class):
    image = Image.open(img_path).convert("RGB")
    image = data_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    predicted_class = idx_to_class[pred_idx.item()]
    confidence = conf.item()
    return predicted_class, confidence

# -----------------------------
# Main
# -----------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/inference_resnet50.py <image_or_folder_path>")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"❌ Path not found: {input_path}")
        sys.exit(1)

    # Load class mapping from training
    # We assume a labels file is available from training
    labels_csv = ROOT_DIR / "dataset" / "labels" / "dataset.csv"
    df = pd.read_csv(labels_csv)
    classes = sorted(df["pest"].unique())
    idx_to_class = {i: cls for i, cls in enumerate(classes)}

    model = load_model(len(classes))

    # Collect all images (recursively if folder)
    image_files = []
    if input_path.is_dir():
        image_files = list(input_path.rglob("*.*"))
    else:
        image_files = [input_path]

    # Filter image formats
    image_files = [f for f in image_files if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

    if not image_files:
        print(f"❌ No images found in {input_path}")
        sys.exit(1)

    print(f"\n📂 Running inference on {len(image_files)} images from: {input_path}")

    results = []
    for img_file in image_files:
        try:
            pred_class, conf = predict_image(model, img_file, idx_to_class)
            print(f"✅ {img_file.name} -> {pred_class} ({conf:.2f})")
            results.append({"image_path": str(img_file), "predicted_class": pred_class, "confidence": conf})
        except Exception as e:
            print(f"⚠️ Could not process {img_file}: {e}")

    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n📊 Predictions saved to {RESULTS_CSV}")

if __name__ == "__main__":
    main()
