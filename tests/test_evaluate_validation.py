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

    def test_level_one_aligns_ids_and_counts_absent_roots(self):
        self.split["label_code_l1"] = ["X", "X", "Y", "Z"]
        self.csv.write_text(
            "projectID,pred_label_code_l1,label_code_l1\n30,Y,X\n20,X,Y\n",
            encoding="utf-8",
        )
        metrics, support, _ = evaluate_validation(
            self.csv, self.split, ["X", "Y", "Z"], level=1
        )
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
        self.assertEqual(support["support"].tolist(), [1, 1, 0])

    def test_cli_reports_confusions_between_roots(self):
        import json
        from contextlib import chdir, redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from src.evaluate_validation import main

        self.split["label_code_l1"] = ["X", "X", "Y", "Y"]
        self.csv.write_text("projectID,modelo\n30,X\n20,X\n", encoding="utf-8")
        folder = self.csv.parent
        (folder / "config.json").write_text(json.dumps({"paths": {"processed": "."}}))
        (folder / "class_maps.json").write_text(json.dumps({
            "level1": {"index_to_code": ["X", "Y"]},
            "level2": {"index_to_code": self.labels},
        }))
        args = ["evaluar", str(self.csv), "--level", "1",
                "--prediction-column", "modelo", "--errores"]
        output = StringIO()
        with chdir(folder), redirect_stdout(output), patch("sys.argv", args), \
             patch("src.evaluate_validation.load_splits", return_value=self.split):
            main()
        self.assertIn("Accuracy: 0.500000", output.getvalue())
        self.assertIn("Errores L1 en validación: 1", output.getvalue())
        self.assertRegex(output.getvalue(), r"Y\s+X\s+1\b")
