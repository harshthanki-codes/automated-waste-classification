import os
import shutil
import random
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

CLASSES = ["Organic", "Recyclable", "non_recyclable"]

# Create processed/train, val, test folders
for split in ["train", "val", "test"]:
    for cls in CLASSES:
        Path(PROCESSED_DIR / split / cls).mkdir(parents=True, exist_ok=True)

def split_class(class_name, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    class_path = RAW_DIR / class_name
    images = list(class_path.glob("*"))
    random.shuffle(images)

    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    # Copy files
    for img in train_imgs:
        shutil.copy(img, PROCESSED_DIR / "train" / class_name)

    for img in val_imgs:
        shutil.copy(img, PROCESSED_DIR / "val" / class_name)

    for img in test_imgs:
        shutil.copy(img, PROCESSED_DIR / "test" / class_name)

for cls in CLASSES:
    print(f"Splitting {cls}...")
    split_class(cls)

print("Done! Data successfully split into train/val/test.")
