"""Pruebas sintéticas del baseline de clase mayoritaria."""

import unittest

import pandas as pd

from src.baseline import baseline_predictions, majority_class


class TestBaseline(unittest.TestCase):

    def test_majority_class(self):
        self.assertEqual(majority_class(["5", "7", "7", "9"]), "7")

    def test_tie_is_deterministic(self):
        self.assertEqual(majority_class(["113", "21", "113", "21"]), "21")
        self.assertEqual(majority_class(["21", "113", "21", "113"]), "21")

    def test_uses_only_train(self):
        # En validación y test domina otra clase; no debe influir.
        df = pd.DataFrame({
            "projectID": ["1", "2", "3", "4", "5", "6", "7", "8"],
            "split": ["train", "train", "train",
                      "val", "val", "val", "test", "test"],
            "label_code_l2": ["A", "A", "B", "B", "B", "B", "B", "B"],
        })
        majority, predictions, y_val = baseline_predictions(df)

        self.assertEqual(majority, "A")
        self.assertEqual(predictions["projectID"].tolist(), ["4", "5", "6"])
        self.assertTrue((predictions["pred_label_code_l2"] == "A").all())
        self.assertEqual(list(predictions.columns),
                         ["projectID", "pred_label_code_l2"])
        self.assertEqual(list(y_val), ["B", "B", "B"])

    def test_empty_train_fails(self):
        with self.assertRaises(ValueError):
            majority_class([])


if __name__ == "__main__":
    unittest.main()
