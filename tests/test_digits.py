import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import predict
import train


def save_digit_image(index, path, invert=False, size=64):
    """Save a dataset digit as a bigger PNG, like a user-drawn image."""
    arr = load_digits().images[index] / 16.0 * 255
    img = Image.fromarray(arr.astype("uint8")).resize((size, size), Image.NEAREST)
    if invert:
        img = Image.fromarray(255 - np.asarray(img))
    img.save(path)


class DigitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # train without saving files so tests do not touch the real model
        cls.best_name, cls.cv_scores, cls.test_acc = train.train(save=False)

    def test_models_reach_high_accuracy(self):
        self.assertGreater(self.test_acc, 0.95)
        self.assertEqual(len(self.cv_scores), 4)

    def test_preprocess_shape_and_range(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            save_digit_image(0, path)
            arr = predict.preprocess(path)
        self.assertEqual(arr.shape, (1, 64))
        self.assertGreaterEqual(arr.min(), 0)
        self.assertLessEqual(arr.max(), 16.0001)

    def test_predicts_digit_images_both_backgrounds(self):
        X_train, X_test, y_train, y_test = train.load_data()
        model = train.get_models()[self.best_name].fit(X_train, y_train)
        labels = load_digits().target
        with tempfile.TemporaryDirectory() as d:
            for idx in (0, 1, 2, 3):
                for invert in (False, True):
                    path = os.path.join(d, f"{idx}_{invert}.png")
                    save_digit_image(idx, path, invert=invert)
                    self.assertEqual(predict.predict_digit(path, model), int(labels[idx]))


if __name__ == "__main__":
    unittest.main()
