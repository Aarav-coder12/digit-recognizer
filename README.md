# Handwritten Digit Recognizer

A small machine learning project that recognises handwritten digits (0-9). It compares four classification models,
picks the best one using cross-validation, tests it on unseen data, and can predict the digit in an image file.
Built with Python and scikit-learn.

## What it does
- Loads the scikit-learn handwritten digits dataset (1,797 images, 8x8 pixels each)
- Splits the data 80/20 (stratified) into training and test sets
- Compares 4 models with 5-fold cross-validation on the training set: Logistic Regression, KNN, SVM (RBF) and Random Forest
- Picks the best model, tests it once on the held-out test set and saves it
- Saves a confusion matrix image and a metrics file in `results/`
- `predict.py` takes any digit image, converts it to the 8x8 format the model expects, and prints the predicted digit

## Results
| Model | 5-fold CV accuracy |
|---|---|
| Logistic Regression | 97.0% |
| KNN (k=3) | 97.2% |
| **SVM (RBF)** | **98.3%** |
| Random Forest | 97.5% |

The SVM scored **98.1% accuracy on the 360 held-out test images**. See `results/confusion_matrix.png`.

## Project structure
```
train.py            compares models, saves the best one and the results
predict.py          predicts the digit in an image
tests/              unittest tests
results/            confusion_matrix.png, metrics.json
requirements.txt
```

## How to run (Windows)
```
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
python predict.py path\to\digit.png
```
Run the tests: `python -m unittest discover tests`

## Limitations
- The dataset has small 8x8 images, so the model is tuned for that format. Real photos or hand-drawn digits
  are shrunk to 8x8 and can lose detail, so accuracy on them will usually be lower than the 98% on the dataset.
- Works best with one dark or light digit centred on a plain background.
- Only the digits 0-9 are supported.
