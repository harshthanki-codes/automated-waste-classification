from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
from io import BytesIO

app = Flask(__name__)

MODEL_PATH = "models/mobilenetv2_best.h5"
IMG_SIZE = 128
CLASS_NAMES = ["non_recyclable", "organic", "recyclable"]

model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_bytes(img_bytes):
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype="float32")
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "no file"}), 400

    file = request.files["file"]
    arr = preprocess_bytes(file.read())
    preds = model.predict(arr)
    idx = int(np.argmax(preds, axis=1)[0])
    conf = float(np.max(preds))

    return jsonify({
        "class": CLASS_NAMES[idx],
        "confidence": conf
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
