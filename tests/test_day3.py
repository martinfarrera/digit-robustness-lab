import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from day3 import (  # noqa: E402
    SHIFT_GROUPS,
    cross_validate_alternative,
    evaluate_logistic_robustness,
    run,
)


class Day3AnalysisTest(unittest.TestCase):
    def test_logistic_evaluation_reports_clean_and_all_shift_scores(self):
        result = evaluate_logistic_robustness()
        self.assertEqual(set(result["shifted_macro_f1"]), {
            "right_1", "left_1", "down_1", "up_1",
            "right_2", "left_2", "down_2", "up_2",
        })
        self.assertEqual(len(result["y_test"]), 450)
        self.assertGreater(result["clean_macro_f1"], 0.9)
        self.assertTrue(all(0 <= score <= 1 for score in result["shifted_macro_f1"].values()))
        self.assertEqual(set(SHIFT_GROUPS), {"horizontal", "vertical"})
        self.assertEqual(
            set(SHIFT_GROUPS["horizontal"] + SHIFT_GROUPS["vertical"]),
            set(result["shifted_macro_f1"]),
        )

    def test_alternative_model_uses_five_stratified_folds(self):
        result = cross_validate_alternative()
        self.assertEqual(result["name"], "knn")
        self.assertEqual(result["cv_folds"], 5)
        self.assertEqual(len(result["fold_macro_f1"]), 5)
        self.assertTrue(all(0 <= score <= 1 for score in result["fold_macro_f1"]))
        self.assertGreaterEqual(result["cv_macro_f1_mean"], 0)
        self.assertGreaterEqual(result["cv_macro_f1_std"], 0)

    def test_run_reports_worst_shift_confusion_and_group_comparison(self):
        report = run()
        self.assertEqual(len(report["worst_shift_confusion_matrix"]), 10)
        self.assertTrue(all(len(row) == 10 for row in report["worst_shift_confusion_matrix"]))
        self.assertIn(report["worst_shift"], report["shifted_macro_f1"])
        self.assertEqual(set(report["group_macro_f1"]), {"horizontal", "vertical"})
        self.assertTrue(all(0 <= value <= 1 for value in report["group_macro_f1"].values()))
        self.assertTrue(all(pair["true"] != pair["predicted"] for pair in report["most_confused_pairs"]))
        self.assertTrue(all(pair["count"] > 0 for pair in report["most_confused_pairs"]))
        self.assertLessEqual(len(report["most_confused_pairs"]), 5)

    def test_cli_is_deterministic_json(self):
        def run_cli():
            result = subprocess.run(
                [sys.executable, "day3.py"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            return result.stdout

        first = run_cli()
        self.assertEqual(first, run_cli())
        report = json.loads(first)
        self.assertIn("alternative_model", report)
        self.assertEqual(report["alternative_model"]["cv_folds"], 5)


if __name__ == "__main__":
    unittest.main()
