import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from pathlib import Path

# Paths
data_dir = Path("data/processed")

IMG_SIZE = 128
BATCH_SIZE = 16
NUM_CLASSES = 3

# Load training data
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir / "train",
    labels="inferred",
    label_mode="categorical",
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=True
)

# Load validation data
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir / "val",
    labels="inferred",
    label_mode="categorical",
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=False
)

# Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.15),
])

# Base model: EfficientNetB0
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False  # freeze for initial training

# Build model
inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train top layers
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8
)

# ---------------- FINE-TUNING (UNFREEZE TOP LAYERS) -----------------

base_model.trainable = True
fine_tune_at = len(base_model.layers) - 45  # Train last 45 layers

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=6
)

# ---------------------------------------------------------------------

# Save final model
model.save("models/efficientnet_b0_best.h5")

print("EfficientNetB0 training complete! Model saved to models/efficientnet_b0_best.h5")
