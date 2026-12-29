import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shifts import SHIFTS, quality_report, shift_images  # noqa: E402


class ShiftImagesTest(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(64, dtype=float).reshape(1, 8, 8) + 1

    def test_right_shift_moves_pixels_and_fills_vacated_column_with_zero(self):
        shifted = shift_images(self.image, dx=1, dy=0)
        np.testing.assert_array_equal(shifted[0, :, 1:], self.image[0, :, :-1])
        np.testing.assert_array_equal(shifted[0, :, 0], np.zeros(8))

    def test_up_shift_by_two_moves_rows_and_fills_bottom_with_zero(self):
        shifted = shift_images(self.image, dx=0, dy=-2)
        np.testing.assert_array_equal(shifted[0, :-2, :], self.image[0, 2:, :])
        np.testing.assert_array_equal(shifted[0, -2:, :], np.zeros((2, 8)))

    def test_zero_shift_is_identity_and_input_is_not_mutated(self):
        original = self.image.copy()
        np.testing.assert_array_equal(shift_images(self.image, 0, 0), original)
        shift_images(self.image, 2, 2)
        np.testing.assert_array_equal(self.image, original)

    def test_accepts_flat_feature_rows_and_returns_same_shape(self):
        flat = self.image.reshape(1, 64)
        shifted = shift_images(flat, dx=-1, dy=1)
        self.assertEqual(shifted.shape, (1, 64))
        np.testing.assert_array_equal(shifted.reshape(1, 8, 8), shift_images(self.image, -1, 1))

    def test_rejects_shifts_larger_than_image(self):
        with self.assertRaisesRegex(ValueError, "shift must be smaller than the image size"):
            shift_images(self.image, dx=8, dy=0)

    def test_shift_grid_covers_one_and_two_pixels_in_four_directions(self):
        self.assertEqual(len(SHIFTS), 8)
        self.assertEqual({max(abs(dx), abs(dy)) for dx, dy in SHIFTS.values()}, {1, 2})


class QualityReportTest(unittest.TestCase):
    def test_report_passes_all_checks_on_digits_dataset(self):
        report = quality_report()
        self.assertEqual(report["n_samples"], 1797)
        self.assertEqual(report["image_shape"], [8, 8])
        self.assertEqual(report["label_counts_min"] >= 170, True)
        self.assertEqual(report["pixel_range"], [0.0, 16.0])
        self.assertTrue(all(report["checks"].values()), report["checks"])
        self.assertEqual(
            set(report["checks"]),
            {"shape_consistent", "all_labels_present", "pixel_range_valid",
             "no_missing_values", "shifts_deterministic", "shifts_preserve_shape"},
        )


class ShiftCliTest(unittest.TestCase):
    def test_cli_prints_report_and_writes_comparison_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            figure = Path(tmp) / "examples.png"
            result = subprocess.run(
                [sys.executable, "shifts.py", "--figure", str(figure)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(all(report["checks"].values()))
            self.assertEqual(report["figure"], str(figure))
            self.assertTrue(figure.exists() and figure.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
