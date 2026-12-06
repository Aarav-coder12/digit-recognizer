"""Predict the digit in an image using the trained model.

Usage:  python predict.py path/to/digit.png
Train first with:  python train.py
"""
import sys

import joblib
import numpy as np
from PIL import Image, ImageOps

from train import MODEL_PATH


def preprocess(image_path):
    """Turn any image into the 64 values the model was trained on.

    The dataset has light digits on a dark background, 8x8 pixels, values 0-16.
    So we: convert to grayscale -> invert if the background is light -> shrink to 8x8 by averaging -> scale to 0-16.
    """
    img = Image.open(image_path).convert("L")
    if np.asarray(img).mean() > 127:  # light background (like a photo of ink on paper)
        img = ImageOps.invert(img)
    img = img.resize((8, 8), Image.BOX)  # BOX = average each block of pixels (works best for shrinking)
    arr = np.asarray(img, dtype=float)
    if arr.max() > 0:
        arr = arr / arr.max() * 16.0
    return arr.reshape(1, 64)


def predict_digit(image_path, model=None):
    model = model or joblib.load(MODEL_PATH)
    return int(model.predict(preprocess(image_path))[0])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py path/to/digit.png")
    print(f"Predicted digit: {predict_digit(sys.argv[1])}")
