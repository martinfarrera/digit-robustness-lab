"""Establish clean-image reference scores for handwritten digit recognition."""
import json

from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


def run():
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, stratify=digits.target, test_size=0.25, random_state=42
    )
    models = {
        "most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    return {
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "classes": sorted(set(y_train.tolist())),
        "macro_f1": {
            name: float(f1_score(y_test, model.fit(x_train, y_train).predict(x_test), average="macro"))
            for name, model in models.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
