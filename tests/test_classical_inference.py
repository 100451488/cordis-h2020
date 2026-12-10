"""Pruebas sintéticas: no utilizan el corpus ni el test real."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.infer_classical_test import SPECS, audit_metrics, fit_fixed, ids, main, predict_fixed, verify_reference


class FakeVectors:
    vector_size = 2
    data = {"alpha": [1.0, 0.0], "beta": [0.0, 1.0]}

    def __contains__(self, token):
        return token in self.data

    def __getitem__(self, tokens):
        return np.asarray([self.data[t] for t in tokens], dtype=np.float32)


class ClassicalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({
            "projectID": ["1", "2", "3", "4", "5"],
            "label_code_l1": ["A", "A", "A", "B", "B"],
            "label_code_l2": ["10", "10", "10", "20", "20"],
        })
        self.tokens = {str(i): ["alpha"] if i <= 3 else ["beta"] for i in range(1, 6)}
        self.target = pd.DataFrame({"projectID": ["8", "7", "6"]})
        self.target_tokens = {"8": ["unseen"], "7": ["beta"], "6": ["alpha"]}

    def test_six_models_keep_ids_and_never_fit_on_target(self):
        state = fit_fixed(self.train, self.tokens, list(SPECS), FakeVectors(), min_df=1, max_df=1.0)
        fitted, vectorizer, _ = state
        self.assertNotIn("unseen", vectorizer.vocabulary_)
        scaler_mean = fitted["w2v_lr_l1"][0].mean_.copy()
        with patch.object(vectorizer, "fit_transform", side_effect=AssertionError("fit on target")):
            predictions = predict_fixed(state, self.target, self.target_tokens)
        self.assertEqual(set(predictions), set(SPECS))
        self.assertNotIn("unseen", vectorizer.vocabulary_)
        np.testing.assert_array_equal(scaler_mean, fitted["w2v_lr_l1"][0].mean_)
        for key, frame in predictions.items():
            level = SPECS[key][1]
            self.assertEqual(list(frame.columns), ["projectID", f"pred_label_code_l{level}"])
            self.assertEqual(frame["projectID"].tolist(), ["8", "7", "6"])
            self.assertFalse(frame.isna().any().any())
        self.assertEqual(predictions["baseline_l1"]["pred_label_code_l1"].tolist(), ["A"] * 3)
        self.assertEqual(predictions["baseline_l2"]["pred_label_code_l2"].tolist(), ["10"] * 3)

    def test_exact_reference_alignment_and_duplicates(self):
        pred = pd.DataFrame({"projectID": ["1", "2"], "pred_label_code_l2": ["10", "20"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.csv"
            pred.iloc[::-1].to_csv(path, index=False)
            verify_reference(pred, path, 2)
            altered = pred.copy()
            altered.loc[0, "pred_label_code_l2"] = "20"
            altered.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                verify_reference(pred, path, 2)
            pd.concat([pred, pred.iloc[[0]]]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                verify_reference(pred, path, 2)
        with self.assertRaises(ValueError):
            ids(pd.DataFrame({"projectID": ["1", "1"]}))

    def test_wrong_validation_metric_blocks_execution(self):
        pred = pd.DataFrame({"projectID": ["1", "2"], "pred_label_code_l2": ["10", "20"]})
        val = pd.DataFrame({"projectID": ["1", "2"], "label_code_l2": ["10", "20"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "tfidf_lr_run.json").write_text(json.dumps({
                "best": {"C": 10, "class_weight": "balanced", "ngram_range": "1-2", "val_macro_f1": 0.5}
            }), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                audit_metrics("tfidf_lr_l2", val, pred, path)

    def test_cli_refuses_test_without_explicit_confirmation(self):
        with patch("sys.argv", ["infer_classical_test", "--partition", "test"]):
            with self.assertRaises(SystemExit) as raised:
                main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
