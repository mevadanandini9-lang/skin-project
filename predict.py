import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np


def _extract_feature(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (64, 64))
    image = image.astype(np.float32) / 255.0
    return image.flatten().reshape(1, -1)


def predict_image(image_path: Path, model_path: Path, labels_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label file not found: {labels_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    features = _extract_feature(image_path)
    probabilities = model.predict_proba(features)[0]
    class_index = int(np.argmax(probabilities))

    print(f"Prediction: {labels[class_index]}")
    print(f"Confidence: {probabilities[class_index] * 100:.2f}%")


def _build_parser():
    parser = argparse.ArgumentParser(description="Run prediction on a skin lesion image")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default="artifacts/skin_model.pkl", help="Path to trained model")
    parser.add_argument("--labels", default="artifacts/labels.json", help="Path to label map JSON")
    return parser


def main():
    args = _build_parser().parse_args()
    predict_image(
        image_path=Path(args.image),
        model_path=Path(args.model),
        labels_path=Path(args.labels),
    )


if __name__ == "__main__":
    main()
