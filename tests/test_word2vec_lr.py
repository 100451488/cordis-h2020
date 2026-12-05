"""Pruebas sintéticas de Word2Vec + LR (T07)."""

import os
import subprocess
import sys
import unittest

import numpy as np

try:
    import gensim  # noqa: F401
except ImportError:  # pragma: no cover
    gensim = None


SMALL_CORPUS = [["solar", "panel", "energy", "grid"]] * 20 + \
               [["gene", "cell", "protein", "dna"]] * 20

TRAIN_SNIPPET = (
    "from tests.test_word2vec_lr import SMALL_CORPUS\n"
    "from src.word2vec_lr import train_word2vec\n"
    "m = train_word2vec(SMALL_CORPUS, params={'vector_size': 8, "
    "'min_count': 1, 'epochs': 5})\n"
    "print(repr(m.wv['solar'].round(6).tolist()))\n"
)


@unittest.skipIf(gensim is None, "gensim no está instalado")
class TestWord2Vec(unittest.TestCase):

    def test_doc_vectors_mean_oov_and_empty(self):
        from gensim.models import KeyedVectors
        from src.word2vec_lr import doc_vectors

        kv = KeyedVectors(vector_size=2)
        kv.add_vectors(["solar", "energy"],
                       np.array([[1.0, 0.0], [3.0, 2.0]], dtype=np.float32))

        X, stats = doc_vectors(
            [["solar", "energy", "unknown"], ["unknown"], []], kv
        )

        np.testing.assert_allclose(X[0], [2.0, 1.0])   # media sin el OOV
        np.testing.assert_allclose(X[1], [0.0, 0.0])   # todo OOV -> cero
        np.testing.assert_allclose(X[2], [0.0, 0.0])   # documento vacío
        self.assertEqual(X.shape, (3, 2))              # no se elimina ninguno
        self.assertEqual(stats["tokens"], 4)
        self.assertEqual(stats["oov_tokens"], 2)
        self.assertEqual(stats["docs_without_known_tokens"], 2)

    def test_vocabulary_only_from_given_tokens(self):
        from src.word2vec_lr import train_word2vec

        model = train_word2vec(SMALL_CORPUS, params={
            "vector_size": 8, "min_count": 1, "epochs": 2,
        })
        self.assertIn("solar", model.wv)
        self.assertNotIn("quantum", model.wv)

    def test_training_is_reproducible_across_processes(self):
        outputs = []
        for hash_seed in ["1", "2"]:
            env = {**os.environ, "PYTHONHASHSEED": hash_seed}
            result = subprocess.run(
                [sys.executable, "-c", TRAIN_SNIPPET],
                capture_output=True, text=True, env=env, check=True,
            )
            outputs.append(result.stdout.strip())
        self.assertEqual(outputs[0], outputs[1])

    def test_search_returns_best_by_macro_f1(self):
        from src.word2vec_lr import run_search

        rng = np.random.default_rng(0)
        X_train = np.vstack([rng.normal(0, 1, (30, 5)),
                             rng.normal(4, 1, (30, 5))])
        y_train = np.array(["A"] * 30 + ["B"] * 30)
        X_val = np.vstack([rng.normal(0, 1, (10, 5)),
                           rng.normal(4, 1, (10, 5))])
        y_val = np.array(["A"] * 10 + ["B"] * 10)

        results, best = run_search(
            X_train, y_train, X_val, y_val,
            {"class_weight": [None, "balanced"], "C": [1.0]},
            verbose=False,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(round(best["macro_f1"], 4),
                         results["val_macro_f1"].max())
        self.assertGreater(best["macro_f1"], 0.9)


if __name__ == "__main__":
    unittest.main()
