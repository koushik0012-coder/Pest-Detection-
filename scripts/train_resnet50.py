#!/usr/bin/env python3
import os
import re
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# -----------------------------
# Paths & Hyperparameters
# -----------------------------
# Resolve project root robustly even when running script from scripts/
try:
    ROOT_DIR = Path(__file__).resolve().parents[1]
except NameError:
    ROOT_DIR = Path.cwd()
DATASET_DIR = ROOT_DIR / "dataset"
LABELS_CSV = DATASET_DIR / "labels" / "dataset.csv"
IMAGES_DIR = DATASET_DIR / "images"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
NUM_EPOCHS = 5
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Data Transforms
# -----------------------------
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    "val": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}

# -----------------------------
# Dataset Loader (robust)
# -----------------------------
class PestDataset(Dataset):
    def __init__(self, csv_file, split="train", transform=None, root_dir=ROOT_DIR):
        df_all = pd.read_csv(csv_file)
        if "image_path" not in df_all.columns or "pest" not in df_all.columns:
            raise ValueError(f"CSV must contain 'image_path' and 'pest' columns. Found columns: {list(df_all.columns)}")

        # normalize separators for easy matching
        df_all["image_path_str"] = df_all["image_path"].astype(str).str.replace("\\\\", "/", regex=False)

        # class mapping should be built from the entire CSV (so train/val/test use the same mapping)
        classes = sorted(df_all["pest"].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # try to select split robustly: look for '/split/' first, otherwise any occurrence of split
        pattern = fr"/{re.escape(split)}/"
        mask = df_all["image_path_str"].str.contains(pattern, regex=True, na=False)
        if not mask.any():
            # fallback: look for the split token anywhere in the path (case-insensitive)
            mask = df_all["image_path_str"].str.contains(fr"{re.escape(split)}", case=False, na=False)

        self.data = df_all[mask].reset_index(drop=True)

        if len(self.data) == 0:
            # helpful diagnostic: show counts for splits found in CSV
            counts = {
                s: int(df_all["image_path_str"].str.contains(fr"/{s}/", regex=True, na=False).sum())
                for s in ("train", "val", "test")
            }
            sample_paths = df_all["image_path_str"].head(10).tolist()
            raise ValueError(
                f"No samples found for split '{split}'.\n"
                f"Counts found in CSV -> train: {counts['train']}, val: {counts['val']}, test: {counts['test']}\n"
                f"First few paths from CSV (for debugging): {sample_paths}\n"
                "Make sure your 'image_path' entries contain the split folder (e.g. '.../train/...') or update the split detection logic."
            )

        self.transform = transform
        self.root_dir = Path(root_dir)

    def __len__(self):
        return len(self.data)

    def _resolve_path(self, rel_path_str, split):
        # Try a sequence of likely locations until the file is found
        rel = str(rel_path_str).replace("\\", "/")
        candidates = []

        p = Path(rel)
        if p.is_absolute():
            candidates.append(p)
        # relative to project root
        candidates.append(self.root_dir / rel)
        # relative to dataset folder
        candidates.append(Path(DATASET_DIR) / rel)
        # relative to dataset/images
        candidates.append(Path(IMAGES_DIR) / rel)
        # if only filename was stored, try to find it under images/<split> recursively
        fname = Path(rel).name
        if (IMAGES_DIR).exists():
            for found in IMAGES_DIR.rglob(fname):
                # prefer files that include the split in their path
                if str(found).lower().count(f"/{split}/") > 0 or str(found).lower().count(f"\\{split}\\") > 0:
                    candidates.insert(0, found)
                    break
            # if none matched split, take first occurrence
            if not any(str(c).endswith(fname) and Path(c).exists() for c in candidates):
                for found in IMAGES_DIR.rglob(fname):
                    candidates.append(found)
                    break

        # return first that exists
        for c in candidates:
            try_path = Path(c)
            if try_path.exists():
                return try_path
        # if none found, raise clear error
        tried = [str(x) for x in candidates]
        raise FileNotFoundError(f"Could not find image file for '{rel}'. Tried: {tried}")

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_rel = row["image_path_str"]
        # determine split from the path string (fallback to 'train' if not found)
        split = "train"
        for tok in ("train", "val", "test"):
            if f"/{tok}/" in img_rel:
                split = tok
                break

        img_path = self._resolve_path(img_rel, split)
        image = Image.open(img_path).convert("RGB")
        label = self.class_to_idx[row["pest"]]
        if self.transform:
            image = self.transform(image)
        return image, label

# -----------------------------
# Training / Evaluation Helpers
# -----------------------------
def train_model(model, dataloaders, criterion, optimizer, num_epochs=NUM_EPOCHS):
    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 30)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss, running_corrects = 0.0, 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += float(loss.item()) * inputs.size(0)
                running_corrects += int(torch.sum(preds == labels.data))

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects / len(dataloaders[phase].dataset)

            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), os.path.join(MODELS_DIR, "resnet50_best.pth"))

    print(f"\n✅ Best Validation Accuracy: {best_acc:.4f}")
    return history

def plot_curves(history):
    if not history["train_loss"]:
        print("No training history to plot.")
        return
    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()

    plot_path = os.path.join(MODELS_DIR, "training_curves.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"\n📊 Training curves saved at {plot_path}")

def evaluate_model(model, test_loader, idx_to_class):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    print("\n📊 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

# -----------------------------
# Main
# -----------------------------
def main():
    print(f"ROOT_DIR = {ROOT_DIR}")
    print(f"LABELS_CSV = {LABELS_CSV}")
    if not LABELS_CSV.exists():
        raise FileNotFoundError(f"CSV file not found at {LABELS_CSV}. Update LABELS_CSV variable or move CSV accordingly.")

    # Create datasets
    train_dataset = PestDataset(LABELS_CSV, split="train", transform=data_transforms["train"])
    val_dataset = PestDataset(LABELS_CSV, split="val", transform=data_transforms["val"])
    test_dataset = PestDataset(LABELS_CSV, split="test", transform=data_transforms["val"])

    print(f"Datasets sizes -> train: {len(train_dataset)}, val: {len(val_dataset)}, test: {len(test_dataset)}")

    dataloaders = {
        "train": DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
    }
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(train_dataset.class_to_idx))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Train
    history = train_model(model, dataloaders, criterion, optimizer, NUM_EPOCHS)

    # Plot training curves
    plot_curves(history)

    # Load best model (if exists) and evaluate
    best_path = os.path.join(MODELS_DIR, "resnet50_best.pth")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        evaluate_model(model, test_loader, train_dataset.idx_to_class)
    else:
        print(f"No best model found at {best_path}; skipping evaluation.")

if __name__ == "__main__":
    main()