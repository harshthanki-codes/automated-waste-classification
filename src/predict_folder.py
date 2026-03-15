import tensorflow as tf
from pathlib import Path
import numpy as np
from tensorflow.keras.preprocessing import image

MODEL_PATH = Path("models/mobilenetv2_best.h5")
IMG_SIZE = 128
CLASS_NAMES = ["non_recyclable", "organic", "recyclable"]

model = tf.keras.models.load_model(MODEL_PATH)

def preprocess(img_path: Path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_one(img_path: Path):
    arr = preprocess(img_path)
    preds = model.predict(arr, verbose=0)
    idx = int(np.argmax(preds, axis=1)[0])
    conf = float(np.max(preds))
    return CLASS_NAMES[idx], conf

if __name__ == "__main__":
    folder = Path("sample_images")  # change to any folder
    for img_path in folder.glob("*.*"):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        label, conf = predict_one(img_path)
        print(f"{img_path.name:30s} -> {label:15s} ({conf:.3f})")
