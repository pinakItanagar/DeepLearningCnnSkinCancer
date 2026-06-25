# ============================================================
# Skin Cancer Detection using CNN
# Dataset: HAM10000 / Skin Cancer MNIST from Kaggle
# Data location: Separate SSD drive
# ============================================================

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# ============================================================
# 1. SSD Dataset Path
# ============================================================

# Change this path according to your SSD location
SSD_DATASET_DIR = Path(r"D:\archive")

METADATA_FILE = SSD_DATASET_DIR / "HAM10000_metadata.csv"
IMAGE_DIR_1 = SSD_DATASET_DIR / "HAM10000_images_part_1"
IMAGE_DIR_2 = SSD_DATASET_DIR / "HAM10000_images_part_2"

# Folder where model and output will be saved
OUTPUT_DIR = Path(r"D:\archive\HAM10000_Output_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Check whether files and folders exist
if not METADATA_FILE.exists():
    raise FileNotFoundError(f"Metadata file not found: {METADATA_FILE}")

if not IMAGE_DIR_1.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR_1}")

if not IMAGE_DIR_2.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR_2}")

print("Dataset path verified successfully.")

# ============================================================
# 2. Basic Configuration
# ============================================================

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 40
RANDOM_STATE = 42

# Optional: check GPU availability
print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices("GPU"))

# ============================================================
# 3. Load Metadata CSV
# ============================================================

df = pd.read_csv(METADATA_FILE)

print("Metadata loaded successfully.")
print("Total metadata records:", len(df))
print(df.head())

# HAM10000 label meaning
label_names = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

df["label"] = df["dx"]
df["label_name"] = df["dx"].map(label_names)

print("\nClass distribution:")
print(df["label"].value_counts())

# ============================================================
# 4. Create Full Image Path from SSD
# ============================================================

def get_image_path(image_id):
    image_name = image_id + ".jpg"

    path1 = IMAGE_DIR_1 / image_name
    path2 = IMAGE_DIR_2 / image_name

    if path1.exists():
        return str(path1)
    elif path2.exists():
        return str(path2)
    else:
        return None

df["image_path"] = df["image_id"].apply(get_image_path)

# Remove rows where image file is missing
df = df.dropna(subset=["image_path"])

print("\nTotal images found:", len(df))
print(df[["image_id", "label", "label_name", "image_path"]].head())

# ============================================================
# 5. Train, Validation and Test Split
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=RANDOM_STATE
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=RANDOM_STATE
)

print("\nDataset split:")
print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))

# ============================================================
# 6. Image Preprocessing and Augmentation
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    zoom_range=0.20,
    width_shift_range=0.10,
    height_shift_range=0.10,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

val_test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_generator = val_test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_generator = val_test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col="image_path",
    y_col="label",
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = len(train_generator.class_indices)

print("\nClass indices:")
print(train_generator.class_indices)

# ============================================================
# 7. Handle Class Imbalance
# ============================================================

class_labels = train_generator.classes

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(class_labels),
    y=class_labels
)

class_weights = dict(enumerate(class_weights_array))

print("\nClass weights:")
print(class_weights)

# ============================================================
# 8. Build Basic CNN Model
# ============================================================

model = Sequential([
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        padding="same",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    ),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.30),

    Conv2D(256, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.40),

    Flatten(),

    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.50),

    Dense(NUM_CLASSES, activation="softmax")
])

model.summary()

# ============================================================
# 9. Compile Model
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ============================================================
# 10. Callbacks
# ============================================================

best_model_path = OUTPUT_DIR / "best_skin_cancer_cnn_model.keras"

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4,
        min_lr=1e-7
    ),

    ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ============================================================
# 11. Train Model
# ============================================================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ============================================================
# 12. Plot Accuracy Graph
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# 13. Plot Loss Graph
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# 14. Evaluate Model on Test Data
# ============================================================

test_loss, test_accuracy = model.evaluate(test_generator)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# ============================================================
# 15. Classification Report
# ============================================================

predictions = model.predict(test_generator)

y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

class_names = list(test_generator.class_indices.keys())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# ============================================================
# 16. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

plt.tight_layout()
plt.show()

# ============================================================
# 17. Save Final Model
# ============================================================

final_model_path = OUTPUT_DIR / "skin_cancer_cnn_final_model.keras"

model.save(final_model_path)

print("\nFinal model saved at:", final_model_path)
print("Best model saved at:", best_model_path)