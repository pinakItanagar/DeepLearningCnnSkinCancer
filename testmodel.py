import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# ============================================================
# 1. Load saved model
# ============================================================

MODEL_PATH = r"C:\HAM10000_Output_model\skin_cancer_cnn_final_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 2. Class labels
# Must follow the same order as train_generator.class_indices
# Usually alphabetical for HAM10000:
# {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
# ============================================================

class_labels = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

full_label_names = {
    "akiec": "Actinic Keratoses and Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions"
}


# ============================================================
# 3. Function to predict single image
# ============================================================

def predict_skin_cancer_image(img_path):
    IMAGE_SIZE = 128

    # Load and resize image
    img = image.load_img(
        img_path,
        target_size=(IMAGE_SIZE, IMAGE_SIZE)
    )

    # Convert image to array
    img_array = image.img_to_array(img)

    # Normalize pixel values same as training
    img_array = img_array / 255.0

    # Add batch dimension: (1, 128, 128, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions[0])
    predicted_label = class_labels[predicted_index]
    predicted_full_name = full_label_names[predicted_label]
    confidence = predictions[0][predicted_index] * 100

    print("\nPrediction Result")
    print("----------------------------")
    print("Predicted Class Code :", predicted_label)
    print("Predicted Class Name :", predicted_full_name)
    print("Confidence           :", round(confidence, 2), "%")

    print("\nAll Class Probabilities:")
    for i, prob in enumerate(predictions[0]):
        label = class_labels[i]
        print(f"{label:6s} - {full_label_names[label]:55s}: {prob * 100:.2f}%")

    # Display image
    plt.imshow(img)
    plt.title(f"Prediction: {predicted_full_name}\nConfidence: {confidence:.2f}%")
    plt.axis("off")
    plt.show()


# ============================================================
# 4. Test with any image path
# ============================================================

TEST_IMAGE_PATH = r"C:\testmodelimage\cn5.jpg"

predict_skin_cancer_image(TEST_IMAGE_PATH)