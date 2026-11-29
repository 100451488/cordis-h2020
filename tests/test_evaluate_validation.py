import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluate_validation import evaluate_validation


class EvaluateValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.csv = Path(directory.name) / "predictions.csv"
        self.split = pd.DataFrame({
            "projectID": [10, 20, 30, 40],
            "split": ["train", "val", "val", "test"],
            "label_code_l2": ["A", "A", "B", "B"],
        })
        self.labels = ["A", "B"]

    def test_reads_unordered_csv_and_uses_official_truth(self):
        self.csv.write_text(
            "projectID,prediccion,label_code_l2\n"
            "30,B,A\n"
            "20,A,B\n",
            encoding="utf-8",
        )
        metrics, per_class, _ = evaluate_validation(
            self.csv, self.split, self.labels, prediction_column="prediccion"
        )
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(per_class["support"].sum(), 2)

    def test_rejects_test_project_replacing_validation_project(self):
        self.csv.write_text(
            "projectID,pred_label_code_l2\n20,A\n40,B\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "projectID"):
            evaluate_validation(self.csv, self.split, self.labels)

    def test_rejects_repeated_project(self):
        self.csv.write_text(
            "projectID,pred_label_code_l2\n20,A\n20,B\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "projectID"):
            evaluate_validation(self.csv, self.split, self.labels)
