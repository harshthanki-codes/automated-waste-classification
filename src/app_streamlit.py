import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "../models/mobilenetv2_best.h5"

st.title("♻ Waste Classification App")
st.write("Upload an image and get prediction")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

CLASS_NAMES = ["organic", "recyclable", "non_recyclable"]
IMG_SIZE = 128

def preprocess(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Predict"):
        img_array = preprocess(image)
        preds = model.predict(img_array)

        idx = np.argmax(preds)
        conf = np.max(preds)

        st.success(f"### 🟢 Prediction: **{CLASS_NAMES[idx]}**")
        st.write(f"### 🔵 Confidence: **{conf:.4f}**")
