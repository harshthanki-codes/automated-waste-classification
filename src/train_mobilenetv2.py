import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Paths (correct for your project)
TRAIN_DIR = "../data/processed/train"
VAL_DIR = "../data/processed/val"

IMG_SIZE = 128
BATCH_SIZE = 32

print("📂 Loading dataset...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    VAL_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Prefetch for performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# MobileNetV2 base model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Freeze base

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("🚀 Training MobileNetV2...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8
)

# Save your best model
SAVE_PATH = "../models/mobilenetv2_best.h5"
print(f"💾 Saving model to {SAVE_PATH}")
model.save(SAVE_PATH)

print("✅ Training complete!")
