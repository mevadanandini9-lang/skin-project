import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def _extract_feature(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (64, 64))
    image = image.astype(np.float32) / 255.0
    return image.flatten()


def _build_feature_matrix(paths):
    return np.stack([_extract_feature(path) for path in paths])


def _use_stratified_split(labels: pd.Series) -> bool:
    counts = labels.value_counts()
    return bool((counts >= 2).all())


def train_model(
    metadata_path: Path,
    image_dir: Path,
    model_output: Path,
    label_output: Path,
    split_output_dir: Path,
    epochs: int,
    batch_size: int,
    val_size: float,
    test_size: float,
    seed: int,
):
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    df = pd.read_csv(metadata_path)
    required_cols = {"image_id", "dx"}
    if not required_cols.issubset(df.columns):
        raise ValueError("Metadata must include columns: image_id, dx")

    df["image_path"] = df["image_id"].apply(lambda image_id: str(image_dir / f"{image_id}.jpg"))
    existing_mask = df["image_path"].apply(lambda p: Path(p).exists())
    missing_count = int((~existing_mask).sum())

    if missing_count > 0:
        print(f"Warning: {missing_count} images listed in metadata were not found and will be skipped.")

    df = df[existing_mask].copy()
    if df.empty:
        raise ValueError("No valid images found after filtering missing files.")

    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["dx"])

    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    if not 0.0 < val_size < 1.0:
        raise ValueError("val_size must be between 0 and 1")

    stratify_labels = df["label"] if _use_stratified_split(df["label"]) else None
    if stratify_labels is None:
        print("Warning: Some classes have fewer than 2 samples. Falling back to non-stratified split.")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )

    stratify_train_val = train_val_df["label"] if _use_stratified_split(train_val_df["label"]) else None
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=seed,
        stratify=stratify_train_val,
    )

    x_train = _build_feature_matrix(train_df["image_path"].tolist())
    y_train = train_df["label"].to_numpy()
    x_val = _build_feature_matrix(val_df["image_path"].tolist())
    y_val = val_df["label"].to_numpy()
    x_test = _build_feature_matrix(test_df["image_path"].tolist())
    y_test = test_df["label"].to_numpy()

    max_depth = max(5, min(20, epochs * 2))
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    val_predictions = model.predict(x_val)
    test_predictions = model.predict(x_test)
    final_acc = accuracy_score(y_val, val_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    label_output.parent.mkdir(parents=True, exist_ok=True)
    split_output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(split_output_dir / "train.csv", index=False)
    val_df.to_csv(split_output_dir / "val.csv", index=False)
    test_df.to_csv(split_output_dir / "test.csv", index=False)

    with model_output.open("wb") as model_file:
        pickle.dump(model, model_file)

    labels = [str(label) for label in encoder.classes_]
    label_output.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    print(f"Saved model to: {model_output}")
    print(f"Saved labels to: {label_output}")
    print(f"Validation accuracy: {final_acc:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Saved split files to: {split_output_dir}")



def _build_parser():
    parser = argparse.ArgumentParser(description="Train skin lesion classification model")
    parser.add_argument("--metadata", default="dataset/HAM10000_metadata.csv", help="Path to metadata CSV")
    parser.add_argument("--images", default="dataset/HAM10000_images", help="Path to image directory")
    parser.add_argument("--model-out", default="artifacts/skin_model.pkl", help="Output model path")
    parser.add_argument("--labels-out", default="artifacts/labels.json", help="Output label map path")
    parser.add_argument("--split-out", default="artifacts/splits", help="Output directory for split CSV files")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Reserved for CLI compatibility")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split ratio within train/val pool")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio from full dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def main():
    args = _build_parser().parse_args()
    train_model(
        metadata_path=Path(args.metadata),
        image_dir=Path(args.images),
        model_output=Path(args.model_out),
        label_output=Path(args.labels_out),
        split_output_dir=Path(args.split_out),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
