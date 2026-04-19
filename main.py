import argparse
from pathlib import Path

from predict import predict_image
from train_model import train_model


def _add_shared_train_args(parser):
    parser.add_argument("--metadata", default="dataset/HAM10000_metadata.csv", help="Path to metadata CSV")
    parser.add_argument("--images", default="dataset/HAM10000_images", help="Path to image directory")
    parser.add_argument("--model-out", default="artifacts/skin_model.pkl", help="Output model path")
    parser.add_argument("--labels-out", default="artifacts/labels.json", help="Output label map path")
    parser.add_argument("--split-out", default="artifacts/splits", help="Output directory for split CSV files")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split ratio within train/val pool")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio from full dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")


def _build_parser():
    parser = argparse.ArgumentParser(description="Skin project CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train model")
    _add_shared_train_args(train_parser)

    predict_parser = subparsers.add_parser("predict", help="Predict class for one image")
    predict_parser.add_argument("--image", required=True, help="Path to input image")
    predict_parser.add_argument("--model", default="artifacts/skin_model.pkl", help="Path to trained model")
    predict_parser.add_argument("--labels", default="artifacts/labels.json", help="Path to label map JSON")

    run_parser = subparsers.add_parser("run", help="Train and then predict in one command")
    _add_shared_train_args(run_parser)
    run_parser.add_argument("--image", required=True, help="Path to input image for post-training prediction")

    return parser


def main():
    args = _build_parser().parse_args()

    if args.command == "train":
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
        return

    if args.command == "predict":
        predict_image(
            image_path=Path(args.image),
            model_path=Path(args.model),
            labels_path=Path(args.labels),
        )
        return

    if args.command == "run":
        model_path = Path(args.model_out)
        labels_path = Path(args.labels_out)
        train_model(
            metadata_path=Path(args.metadata),
            image_dir=Path(args.images),
            model_output=model_path,
            label_output=labels_path,
            split_output_dir=Path(args.split_out),
            epochs=args.epochs,
            batch_size=args.batch_size,
            val_size=args.val_size,
            test_size=args.test_size,
            seed=args.seed,
        )
        predict_image(
            image_path=Path(args.image),
            model_path=model_path,
            labels_path=labels_path,
        )


if __name__ == "__main__":
    main()
