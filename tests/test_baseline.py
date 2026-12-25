import json
import subprocess
import sys
import unittest
from pathlib import Path


class BaselineTest(unittest.TestCase):
    def test_cli_reports_reproducible_clean_test_scores(self):
        def run_cli():
            result = subprocess.run(
                [sys.executable, "baseline.py"],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            return result.stdout

        output = run_cli()
        self.assertEqual(output, run_cli())
        report = json.loads(output)
        self.assertEqual((report["train_samples"], report["test_samples"]), (1347, 450))
        self.assertEqual(report["classes"], list(range(10)))
        scores = report["macro_f1"]
        self.assertTrue(all(0 <= value <= 1 for value in scores.values()))
        self.assertGreater(scores["logistic_regression"], scores["most_frequent"])
