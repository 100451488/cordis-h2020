import unittest

import pandas as pd

from src.evaluation import evaluate_multiclass


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.Series(["A", "A", "A", "B"], index=[101, 102, 103, 104])

    def test_majority_prediction(self):
        predictions = pd.Series("A", index=self.truth.index)
        metrics, per_class, confusion = evaluate_multiclass(
            self.truth, predictions, ["A", "B"]
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 3 / 7)
        self.assertEqual(per_class.loc["B", "support"], 1)
        self.assertEqual(per_class.loc["B", "f1"], 0)
        self.assertEqual(confusion.loc["B", "A"], 1)
        self.assertEqual(confusion.loc["A", "B"], 0)

    def test_aligns_predictions_by_project_id(self):
        predictions = self.truth.iloc[::-1]
        metrics, _, _ = evaluate_multiclass(self.truth, predictions, ["A", "B"])
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_rejects_different_projects(self):
        predictions = self.truth.rename(index={104: 999})
        with self.assertRaisesRegex(ValueError, "projectID"):
            evaluate_multiclass(self.truth, predictions, ["A", "B"])

    def test_preserves_fixed_classes_even_if_absent(self):
        metrics, per_class, _ = evaluate_multiclass(
            self.truth, self.truth, ["B", "A", "C"]
        )
        self.assertEqual(per_class.index.tolist(), ["B", "A", "C"])
        self.assertEqual(per_class.loc["C", "support"], 0)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
