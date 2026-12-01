"""Pruebas sintéticas de procedencia y protocolo numérico."""

import unittest

import pandas as pd

from src.model_provenance import build_provenance, compare_provenance
from src.tfidf_lr import LR_MAX_ITER, LR_TOL
from src.word2vec_lr import make_model


class ModelProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "projectID": [1, 2, 3],
            "split": ["train", "train", "val"],
            "label_code_l2": ["A", "B", "A"],
            "summary": ["alpha", "beta", "gamma"],
        })
        self.tokens = {"1": ["alpha"], "2": ["beta"], "3": ["gamma"]}

    def test_hash_distinguishes_order_from_content(self):
        a = build_provenance(self.frame, self.tokens)
        b = build_provenance(self.frame.iloc[[1, 0, 2]], self.tokens)
        self.assertEqual(a["train"]["canonical_sha256"], b["train"]["canonical_sha256"])
        self.assertNotEqual(a["train"]["ordered_sha256"], b["train"]["ordered_sha256"])
        self.assertEqual(a["val"], b["val"])
        with self.assertRaisesRegex(ValueError, "ordered_sha256"):
            compare_provenance({"provenance": a}, {"provenance": b})

    def test_changed_tokens_and_labels_are_detected(self):
        a = build_provenance(self.frame, self.tokens)
        for frame, tokens in [
            (self.frame, {**self.tokens, "3": ["other"]}),
            (self.frame.assign(label_code_l2=["A", "B", "B"]), self.tokens),
        ]:
            b = build_provenance(frame, tokens)
            self.assertEqual(a["train"], b["train"])
            with self.assertRaisesRegex(ValueError, "canonical_sha256"):
                compare_provenance({"provenance": a}, {"provenance": b})

    def test_equal_and_legacy_manifests(self):
        a = {"provenance": build_provenance(self.frame, self.tokens)}
        self.assertTrue(compare_provenance(a, a))
        with self.assertRaisesRegex(ValueError, "regenerar"):
            compare_provenance(a, {})

    def test_reject_test_and_mismatched_ids(self):
        with self.assertRaisesRegex(ValueError, "solo train y val"):
            build_provenance(self.frame.assign(split=["train", "train", "test"]), self.tokens)
        with self.assertRaisesRegex(ValueError, "IDs"):
            build_provenance(self.frame, {**self.tokens, "4": ["extra"]})

    def test_word2vec_uses_reference_lr(self):
        model = make_model(1.0, None)[-1]
        self.assertEqual(model.tol, LR_TOL)
        self.assertEqual(model.max_iter, LR_MAX_ITER)


if __name__ == "__main__":
    unittest.main()
