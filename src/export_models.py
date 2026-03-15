import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path("models/mobilenetv2_best.h5")
TFLITE_PATH = Path("models/mobilenetv2_best.tflite")

print("Loading Keras model...")
model = tf.keras.models.load_model(MODEL_PATH)

# --------- TFLite ----------
print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

TFLITE_PATH.write_bytes(tflite_model)
print(f"Saved TFLite model to {TFLITE_PATH}")
