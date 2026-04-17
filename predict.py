import tensorflow as tf
import numpy as np
import cv2

# Load model
model = tf.keras.models.load_model("skin_model.h5")

classes = [
    "Melanoma",
    "Melanocytic Nevi",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis",
    "Dermatofibroma",
    "Vascular Lesions"
]

def predict_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print("Error: Image not found")
        return

    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))

    predictions = model.predict(img)[0]
    class_index = np.argmax(predictions)

    print("Prediction:", classes[class_index])
    print("Confidence:", round(predictions[class_index] * 100, 2), "%")

predict_image("test.jpg")