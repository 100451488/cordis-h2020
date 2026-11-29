import unittest

import pandas as pd

from src.error_analysis import summarize_l2_errors
from src.evaluation import evaluate_multiclass


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.roots = {"A1": "A", "A2": "A", "B1": "B"}
        self.truth = pd.Series(
            ["A1", "A1", "A1", "A2", "B1", "B1"], index=range(101, 107)
        )

    def matrix(self, predictions):
        _, _, confusion = evaluate_multiclass(self.truth, predictions, list(self.roots))
        return confusion

    def test_counts_within_root_and_cross_root_errors(self):
        pred = pd.Series(["A1", "A2", "B1", "A2", "B1", "B1"], index=self.truth.index)
        errors = summarize_l2_errors(self.matrix(pred), self.roots)
        self.assertEqual(errors["real"].tolist(), ["A1", "A1"])
        self.assertEqual(errors["predicha"].tolist(), ["A2", "B1"])
        self.assertEqual(errors["errores"].tolist(), [1, 1])
        self.assertEqual(errors["soporte_real"].tolist(), [3, 3])
        self.assertEqual(errors["cambia_raiz_l1"].tolist(), [False, True])
        for percent in errors["porcentaje_de_la_clase_real"]:
            self.assertAlmostEqual(percent, 100 / 3)

    def test_perfect_predictions_with_absent_class(self):
        truth = self.truth.iloc[:3]
        _, _, confusion = evaluate_multiclass(truth, truth, list(self.roots))
        errors = summarize_l2_errors(confusion, self.roots)
        self.assertTrue(errors.empty)
        self.assertIn("cambia_raiz_l1", errors.columns)

    def test_missing_root_identifies_the_code(self):
        with self.assertRaisesRegex(ValueError, "B1"):
            summarize_l2_errors(self.matrix(self.truth), {"A1": "A", "A2": "A"})
