import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.evaluate_test import evaluate_test, main


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.csv = Path(directory.name) / "predictions.csv"
        self.split = pd.DataFrame({
            "projectID": [10, 20, 30, 40],
            "split": ["train", "val", "test", "test"],
            "label_code_l1": ["X", "Y", "X", "Y"],
            "label_code_l2": ["A", "B", "A", "B"],
        })

    def test_l2_aligns_ids_and_keeps_canonical_class_order(self):
        self.csv.write_text(
            "projectID,pred_label_code_l2,label_code_l2\n40,B,A\n30,A,B\n",
            encoding="utf-8",
        )
        labels = ["B", "C", "A"]
        metrics, per_class, confusion = evaluate_test(self.csv, self.split, labels)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
        self.assertEqual(per_class.index.tolist(), labels)
        self.assertEqual(per_class["support"].tolist(), [1, 0, 1])
        self.assertEqual(confusion.index.tolist(), labels)
        self.assertEqual(confusion.columns.tolist(), labels)

    def test_l1_uses_official_roots_and_custom_prediction_column(self):
        self.csv.write_text("projectID,modelo\n30,Y\n40,Y\n", encoding="utf-8")
        metrics, _, confusion = evaluate_test(
            self.csv, self.split, ["Y", "X"], prediction_column="modelo", level=1
        )
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(confusion.loc["X", "Y"], 1)

    def test_rejects_non_test_id_even_when_row_count_matches(self):
        for foreign_id in [10, 20]:
            with self.subTest(project_id=foreign_id):
                self.csv.write_text(
                    f"projectID,pred_label_code_l2\n30,A\n{foreign_id},B\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "projectID"):
                    evaluate_test(self.csv, self.split, ["A", "B"])

    def test_test_cli_reports_confusions_across_roots(self):
        folder = self.csv.parent
        self.csv.write_text("projectID,pred_label_code_l2\n40,A\n30,A\n", encoding="utf-8")
        files = {
            "config.json": {"paths": {"processed": "."}},
            "class_maps.json": {"level2": {"index_to_code": ["A", "B"]}},
            "hierarchy_l2_to_l1.json": {"A": "X", "B": "Y"},
        }
        for name, data in files.items():
            (folder / name).write_text(json.dumps(data), encoding="utf-8")
        output = StringIO()
        with chdir(folder), redirect_stdout(output), \
             patch("sys.argv", ["evaluar", str(self.csv), "--errores"]), \
             patch("src.evaluate_test.load_splits", return_value=self.split):
            main()
        report = output.getvalue()
        self.assertIn("Proyectos de test: 2", report)
        self.assertIn("Accuracy: 0.500000", report)
        self.assertIn("Macro-F1: 0.333333", report)
        self.assertIn("Métricas por clase:", report)
        self.assertIn("Matriz de confusión", report)
        self.assertIn("De ellos, cambian de raíz L1: 1", report)
