import os
import json
import shutil
import random
import pandas as pd

# Project root
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "datasets_config.json")
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")

# Train/Val/Test split ratios
SPLITS = {"train": 0.7, "val": 0.2, "test": 0.1}


def prepare_directories():
    """Create required dataset directories"""
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(IMAGES_DIR, split), exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)


def get_class_name(crop, folder_name):
    """Generate standardized class name"""
    return f"{crop}_{folder_name.replace(' ', '_').lower()}"


def copy_images(crop, crop_path, records):
    """Copy images into train/val/test folders and record metadata"""
    for root, dirs, files in os.walk(crop_path):  # recursive search
        if not files:
            continue

        pest = os.path.basename(root)  # last folder is pest name
        class_name = get_class_name(crop, pest)

        images = [os.path.join(root, img) for img in files if img.lower().endswith((".jpg", ".png", ".jpeg"))]

        if len(images) == 0:
            continue

        random.shuffle(images)
        n_total = len(images)
        n_train = int(n_total * SPLITS["train"])
        n_val = int(n_total * SPLITS["val"])

        split_data = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:]
        }

        for split, imgs in split_data.items():
            dest_dir = os.path.join(IMAGES_DIR, split, class_name)
            os.makedirs(dest_dir, exist_ok=True)

            for idx, img_path in enumerate(imgs, start=1):
                new_name = f"{class_name}_{idx}{os.path.splitext(img_path)[1]}"
                dest_path = os.path.join(dest_dir, new_name)

                shutil.copy(img_path, dest_path)

                records.append({
                    "sno": len(records) + 1,
                    "crop": crop,
                    "pest": pest,
                    "split": split,
                    "image_path": dest_path.replace(ROOT_DIR + os.sep, "")
                })


def main():
    # Load dataset config
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    prepare_directories()
    records = []

    for crop, crop_path in config.items():
        full_path = os.path.join(ROOT_DIR, crop_path)
        print(f"📂 Processing {crop} dataset at: {full_path}")
        copy_images(crop, full_path, records)

    # Save dataset CSV
    df = pd.DataFrame(records)
    csv_path = os.path.join(LABELS_DIR, "dataset.csv")
    df.to_csv(csv_path, index=False)

    print(f"\n✅ Dataset prepared at {IMAGES_DIR}")
    print(f"✅ CSV saved at {csv_path}")
    print(f"✅ Total records: {len(records)}")


if __name__ == "__main__":
    main()
