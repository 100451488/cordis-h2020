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
            "label_code_l1": ["X", "Y", "X"],
            "summary": ["alpha", "beta", "gamma"],
        })
        self.tokens = {"1": ["alpha"], "2": ["beta"], "3": ["gamma"]}

    def test_hash_distinguishes_order_from_content(self):
        a = build_provenance(self.frame, self.tokens)
        b = build_provenance(self.frame.iloc[[1, 0, 2]], self.tokens)
        self.assertEqual(a["train"]["corpus"]["canonical_sha256"], b["train"]["corpus"]["canonical_sha256"])
        self.assertNotEqual(a["train"]["corpus"]["ordered_sha256"], b["train"]["corpus"]["ordered_sha256"])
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

    def test_changed_label_only_affects_its_own_level(self):
        for level in (1, 2):
            column = f"label_code_l{level}"
            changed = self.frame.copy()
            changed.loc[2, column] = "changed"
            for measured in (1, 2):
                with self.subTest(changed=level, measured=measured):
                    a = build_provenance(self.frame, self.tokens, level=measured)
                    b = build_provenance(changed, self.tokens, level=measured)
                    if level == measured:
                        self.assertEqual(a["val"]["corpus"], b["val"]["corpus"])
                        with self.assertRaisesRegex(ValueError, "val/target"):
                            compare_provenance({"provenance": a}, {"provenance": b})
                    else:
                        self.assertEqual(a, b)

    def test_cross_level_comparison_requires_explicit_corpus_mode(self):
        a = {"provenance": build_provenance(self.frame, self.tokens, level=1)}
        b = {"provenance": build_provenance(self.frame, self.tokens, level=2)}
        with self.assertRaisesRegex(ValueError, "Niveles diferentes"):
            compare_provenance(a, b)
        self.assertTrue(compare_provenance(a, b, corpus_only=True))
        tokens = {**self.tokens, "3": ["other"]}
        b = {"provenance": build_provenance(self.frame, tokens, level=2)}
        with self.assertRaisesRegex(ValueError, "val/corpus"):
            compare_provenance(a, b, corpus_only=True)

    def test_equal_and_legacy_manifests(self):
        a = {"provenance": build_provenance(self.frame, self.tokens)}
        self.assertTrue(compare_provenance(a, a))
        with self.assertRaisesRegex(ValueError, "regenerar"):
            compare_provenance(a, {})
        for mode in (True, False):
            with self.assertRaisesRegex(ValueError, "regenerar"):
                compare_provenance(a, {"provenance": {"schema": 1}}, corpus_only=mode)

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
