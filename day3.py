"""Measure classifier robustness to controlled digit translations."""
import json

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from shifts import SHIFTS, shift_images

SHIFT_GROUPS = {
    "horizontal": ["right_1", "left_1", "right_2", "left_2"],
    "vertical": ["down_1", "up_1", "down_2", "up_2"],
}
LABELS = list(range(10))


def load_split():
    """Return the fixed, stratified split used by the clean baseline."""
    digits = load_digits()
    return train_test_split(
        digits.data,
        digits.target,
        stratify=digits.target,
        test_size=0.25,
        random_state=42,
    )


def evaluate_logistic_robustness():
    """Fit on clean training data and evaluate clean and shifted test images."""
    x_train, x_test, y_train, y_test = load_split()
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train, y_train)

    clean_predictions = model.predict(x_test)
    shifted_predictions = {}
    shifted_scores = {}
    for name, (dx, dy) in SHIFTS.items():
        predictions = model.predict(shift_images(x_test, dx, dy))
        shifted_predictions[name] = predictions
        shifted_scores[name] = float(f1_score(y_test, predictions, average="macro"))

    return {
        "model": model,
        "y_test": y_test,
        "clean_macro_f1": float(f1_score(y_test, clean_predictions, average="macro")),
        "shifted_macro_f1": shifted_scores,
        "shifted_predictions": shifted_predictions,
    }


def cross_validate_alternative():
    """Evaluate a simple nearest-neighbor alternative with fixed stratified folds."""
    x_train, _, y_train, _ = load_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        KNeighborsClassifier(n_neighbors=3),
        x_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
    )
    return {
        "name": "knn",
        "cv_folds": 5,
        "fold_macro_f1": [float(score) for score in scores],
        "cv_macro_f1_mean": float(scores.mean()),
        "cv_macro_f1_std": float(scores.std()),
    }


def _group_means(scores):
    return {
        group: float(sum(scores[name] for name in names) / len(names))
        for group, names in SHIFT_GROUPS.items()
    }


def _confused_pairs(matrix, limit=5):
    pairs = [
        {"true": true_label, "predicted": predicted_label, "count": int(matrix[true_label, predicted_label])}
        for true_label in LABELS
        for predicted_label in LABELS
        if true_label != predicted_label and matrix[true_label, predicted_label] > 0
    ]
    return sorted(pairs, key=lambda pair: (-pair["count"], pair["true"], pair["predicted"]))[:limit]


def run():
    """Build the deterministic day-3 robustness report."""
    evaluation = evaluate_logistic_robustness()
    scores = evaluation["shifted_macro_f1"]
    worst_shift = min(scores, key=lambda name: (scores[name], name))
    matrix = confusion_matrix(
        evaluation["y_test"], evaluation["shifted_predictions"][worst_shift], labels=LABELS
    )
    return {
        "clean_test_macro_f1": evaluation["clean_macro_f1"],
        "shifted_macro_f1": scores,
        "group_macro_f1": _group_means(scores),
        "worst_shift": worst_shift,
        "worst_shift_confusion_matrix": matrix.tolist(),
        "most_confused_pairs": _confused_pairs(matrix),
        "alternative_model": cross_validate_alternative(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
