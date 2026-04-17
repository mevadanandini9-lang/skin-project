import pandas as pd
import tensorflow as tf
import numpy as np
import os
from sklearn.model_selection import train_test_split

df = pd.read_csv("dataset/HAM10000_metadata.csv")
print(df.head())

image_folder = "dataset/HAM10000_images"  

df["image_path"] = df["image_id"].apply(lambda x: os.path.join(image_folder, x + ".jpg"))

print("Checking missing files...")

missing = 0

for path in df["image_path"].values[:200]:  # test first 200
    if not os.path.exists(path):
        print("Missing:", path)
        missing += 1

print("Total missing in sample:", missing)






from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df["label"] = le.fit_transform(df["dx"])

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (224, 224))
    image = image / 255.0
    return image, label

train_ds = tf.data.Dataset.from_tensor_slices((train_df["image_path"], train_df["label"]))
train_ds = train_ds.map(load_image).batch(32)

val_ds = tf.data.Dataset.from_tensor_slices((val_df["image_path"], val_df["label"]))
val_ds = val_ds.map(load_image).batch(32)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224,224,3)),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(le.classes_), activation='softmax')
])


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_ds, validation_data=val_ds, epochs=10)

model.save("skin_model.h5")