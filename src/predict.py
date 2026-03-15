import argparse
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from pathlib import Path

MODEL_PATH = Path("models/mobilenetv2_best.h5")
IMG_SIZE = 128
CLASS_NAMES = ["non_recyclable", "organic", "recyclable"]

print(f"Loading model from {MODEL_PATH} ...")
model = tf.keras.models.load_model(MODEL_PATH)

def preprocess(img_path: str):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)      # values 0–255
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(img_path: str):
    arr = preprocess(img_path)
    preds = model.predict(arr)
    class_idx = np.argmax(preds, axis=1)[0]
    confidence = float(np.max(preds))
    return CLASS_NAMES[class_idx], confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict waste category from image")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    label, conf = predict(args.image)
    print("\n========================")
    print(f"Image      : {args.image}")
    print(f"Prediction : {label}")
    print(f"Confidence : {conf:.4f}")
    print("========================\n")
