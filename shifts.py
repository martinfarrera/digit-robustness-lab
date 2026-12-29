"""Controlled pixel translations and data-quality checks for the digits dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

IMAGE_SIZE = 8
MAX_PIXEL = 16.0

# Named translations: (dx, dy), where +dx moves right and +dy moves down.
SHIFTS = {
    "right_1": (1, 0), "left_1": (-1, 0), "down_1": (0, 1), "up_1": (0, -1),
    "right_2": (2, 0), "left_2": (-2, 0), "down_2": (0, 2), "up_2": (0, -2),
}


def shift_images(images, dx, dy):
    """Translate images by whole pixels, filling vacated pixels with zero (background).

    Accepts either flat rows of 64 features or arrays of 8x8 images and returns
    a new array with the same shape as the input.
    """
    images = np.asarray(images, dtype=float)
    if abs(dx) >= IMAGE_SIZE or abs(dy) >= IMAGE_SIZE:
        raise ValueError("shift must be smaller than the image size")
    grid = images.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    shifted = np.zeros_like(grid)
    src_rows = slice(max(0, -dy), IMAGE_SIZE - max(0, dy))
    dst_rows = slice(max(0, dy), IMAGE_SIZE - max(0, -dy))
    src_cols = slice(max(0, -dx), IMAGE_SIZE - max(0, dx))
    dst_cols = slice(max(0, dx), IMAGE_SIZE - max(0, -dx))
    shifted[:, dst_rows, dst_cols] = grid[:, src_rows, src_cols]
    return shifted.reshape(images.shape)


def quality_report(digits=None):
    """Summarize dataset integrity and verify that every shift is deterministic."""
    digits = digits if digits is not None else load_digits()
    data, images, target = digits.data, digits.images, digits.target
    counts = np.bincount(target, minlength=10)
    shifted = {name: shift_images(data, dx, dy) for name, (dx, dy) in SHIFTS.items()}
    checks = {
        "shape_consistent": data.shape == (len(target), IMAGE_SIZE ** 2)
        and images.shape == (len(target), IMAGE_SIZE, IMAGE_SIZE)
        and np.array_equal(images.reshape(len(target), -1), data),
        "all_labels_present": bool((counts > 0).all()) and len(counts) == 10,
        "pixel_range_valid": bool(data.min() >= 0 and data.max() <= MAX_PIXEL),
        "no_missing_values": not bool(np.isnan(data).any()),
        "shifts_deterministic": all(
            np.array_equal(shifted[name], shift_images(data, dx, dy))
            for name, (dx, dy) in SHIFTS.items()
        ),
        "shifts_preserve_shape": all(array.shape == data.shape for array in shifted.values()),
    }
    return {
        "n_samples": int(len(target)),
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "label_counts_min": int(counts.min()),
        "label_counts_max": int(counts.max()),
        "pixel_range": [float(data.min()), float(data.max())],
        "mean_ink_lost_by_shift": {
            name: round(float(1 - array.sum() / data.sum()), 4) for name, array in shifted.items()
        },
        "checks": {name: bool(value) for name, value in checks.items()},
    }


def save_examples(path, n_examples=5):
    """Save a grid comparing clean images with each controlled translation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    digits = load_digits()
    rng = np.random.default_rng(42)
    indices = rng.choice(len(digits.target), size=n_examples, replace=False)
    columns = ["clean", *SHIFTS]
    fig, axes = plt.subplots(n_examples, len(columns), figsize=(len(columns) * 1.1, n_examples * 1.2))
    for row, index in enumerate(indices):
        for col, name in enumerate(columns):
            image = digits.images[index]
            if name != "clean":
                image = shift_images(image, *SHIFTS[name])
            ax = axes[row, col]
            ax.imshow(image, cmap="gray_r", vmin=0, vmax=MAX_PIXEL)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(name, fontsize=8)
            if col == 0:
                ax.set_ylabel(f"label {digits.target[index]}", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", default="reports/shift_examples.png", help="where to save the example grid")
    args = parser.parse_args()
    report = quality_report()
    report["figure"] = str(save_examples(args.figure))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
