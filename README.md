# skin-project

Skin lesion classification project with train and inference CLI commands.

## 1. Setup

Create and activate a virtual environment:

	python3 -m venv .venv
	source .venv/bin/activate

Install dependencies:

	pip install -e .

## 2. Dataset layout

Expected structure:

	dataset/
	  HAM10000_metadata.csv
	  HAM10000_images/
		ISIC_xxxxx.jpg

## 3. Train

	python main.py train --metadata dataset/HAM10000_metadata.csv --images dataset/HAM10000_images

Recommended split method:

- Stratified split by diagnosis label to preserve class distribution.
- Train/val/test flow:
	- First split full dataset into train+val and test (`--test-size`, default 0.2).
	- Then split train+val into train and validation (`--val-size`, default 0.2).

Split files are exported to:

- artifacts/splits/train.csv
- artifacts/splits/val.csv
- artifacts/splits/test.csv

Outputs are written to:

- artifacts/skin_model.pkl
- artifacts/labels.json

## 4. Predict

	python main.py predict --image test.jpg

## 5. One command: train + predict

	python main.py run --metadata dataset/HAM10000_metadata.csv --images dataset/HAM10000_images --image test.jpg

## 6. Optional direct module usage

	python train_model.py --metadata dataset/HAM10000_metadata.csv --images dataset/HAM10000_images
	python predict.py --image test.jpg