"""Train and compare classifiers on the scikit-learn handwritten digits dataset.

Steps: split data -> compare 4 models with 5-fold cross-validation on the training set
-> pick the best -> evaluate once on the held-out test set -> save the model,
a confusion-matrix image and a metrics file.

Run with:  python train.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
RESULTS_DIR = os.path.join(HERE, "results")


def get_models():
    """Four candidate models. Scaling is part of the pipeline so it is fitted only on training data."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN (k=3)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }


def load_data():
    digits = load_digits()
    X, y = digits.data, digits.target  # X: 1797 samples x 64 pixels (8x8 images, values 0-16)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def train(save=True):
    X_train, X_test, y_train, y_test = load_data()

    # 1) Compare models using cross-validation on the training data only.
    cv_scores = {}
    for name, model in get_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=5)
        cv_scores[name] = float(scores.mean())
        print(f"{name:22s} CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # 2) Refit the best model and test it once on unseen data.
    best_name = max(cv_scores, key=cv_scores.get)
    best_model = get_models()[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    print(f"\nBest model: {best_name}")
    print(f"Test accuracy: {test_acc:.4f}\n")
    print(classification_report(y_test, y_pred))

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
        ax.set_title(f"{best_name} - test accuracy {test_acc:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=120)
        plt.close(fig)
        with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
            json.dump({"cv_accuracy": cv_scores, "best_model": best_name,
                       "test_accuracy": test_acc, "train_size": len(y_train),
                       "test_size": len(y_test)}, f, indent=2)
        print(f"Saved model to {MODEL_PATH} and results to {RESULTS_DIR}")
    return best_name, cv_scores, test_acc


if __name__ == "__main__":
    train()
