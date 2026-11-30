"""Pruebas sintéticas de preprocesamiento y TF-IDF + LR (T06)."""

import unittest

import numpy as np

from src.tfidf_lr import joined, make_vectorizer, run_search


class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from src.preprocessing import tokenize_texts
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("spaCy no está instalado")
        cls.tokenize_texts = staticmethod(tokenize_texts)

    def test_lemmas_lowercase_no_stopwords(self):
        tokens = self.tokenize_texts(
            ["The Networks of 2020 are networking in EU labs!"]
        )[0]
        self.assertIn("network", tokens)
        self.assertNotIn("the", tokens)       # stopword
        self.assertNotIn("2020", tokens)      # número
        self.assertNotIn("eu", tokens)        # menos de 3 caracteres
        self.assertTrue(all(token == token.lower() for token in tokens))

    def test_order_and_empty_text(self):
        result = self.tokenize_texts(["solar energy", "", "quantum physics"])
        self.assertEqual(len(result), 3)
        self.assertEqual(result[1], [])
        self.assertIn("quantum", result[2])


class TestTfidfOnlyTrain(unittest.TestCase):

    def test_vocabulary_comes_only_from_train(self):
        train = joined([["solar", "panel"]] * 6 + [["gene", "cell"]] * 6)
        val = joined([["quantum", "solar"]] * 3)
        vectorizer = make_vectorizer((1, 1))
        vectorizer.set_params(min_df=1, max_df=1.0)
        vectorizer.fit(train)
        self.assertNotIn("quantum", vectorizer.vocabulary_)
        X_val = vectorizer.transform(val)
        self.assertEqual(X_val.shape[1], len(vectorizer.vocabulary_))

    def test_bigrams_are_built(self):
        vectorizer = make_vectorizer((1, 2))
        vectorizer.set_params(min_df=1, max_df=1.0)
        vectorizer.fit(joined([["climate", "change"], ["machine", "learning"]]))
        self.assertIn("climate change", vectorizer.vocabulary_)

    def test_search_selects_by_validation_macro_f1(self):
        rng = np.random.default_rng(0)
        words = {"A": ["solar", "panel", "energy"],
                 "B": ["gene", "cell", "protein"],
                 "C": ["court", "law", "policy"]}

        def sample(label, n):
            return [list(rng.choice(words[label], 4)) for _ in range(n)]

        train_tokens, y_train, val_tokens, y_val = [], [], [], []
        for label in words:
            train_tokens += sample(label, 10)
            y_train += [label] * 10
            val_tokens += sample(label, 4)
            y_val += [label] * 4

        grid = {"ngram_range": [(1, 1)],
                "class_weight": [None, "balanced"],
                "C": [1.0]}
        import src.tfidf_lr as module
        old = dict(module.TFIDF_FIXED)
        module.TFIDF_FIXED.update(min_df=1, max_df=1.0)
        try:
            results, best = run_search(
                joined(train_tokens), np.array(y_train),
                joined(val_tokens), np.array(y_val), grid, verbose=False,
            )
        finally:
            module.TFIDF_FIXED.clear()
            module.TFIDF_FIXED.update(old)

        self.assertEqual(len(results), 2)
        self.assertEqual(round(best["macro_f1"], 4),
                         results["val_macro_f1"].max())
        self.assertGreater(best["macro_f1"], 0.9)
        self.assertEqual(len(best["y_pred"]), len(y_val))


if __name__ == "__main__":
    unittest.main()
