"""Comprueba la selección de particiones y la caché de Word2Vec."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import word2vec_lr


class StopAfterCheckingTokens(Exception):
    pass


class Word2VecIntegrationTests(unittest.TestCase):
    def test_cli_model_loads_in_another_process(self):
        from gensim.models import Word2Vec

        # El proceso productor ejecuta el módulo con la identidad de la CLI.
        producer = dedent("""
            import runpy
            import sys
            from unittest.mock import patch
            import pandas as pd

            texts = ["solar panel", "gene cell"] * 9
            frame = pd.DataFrame({
                "projectID": range(18), "summary": texts,
                "split": ["train"] * 16 + ["val"] * 2,
                "label_code_l2": ["33", "35"] * 9,
            })
            tokens = {str(i): text.split() for i, text in enumerate(texts)}
            sys.argv = ["word2vec_lr", "--quick"]
            with patch("src.load_splits.load_splits", return_value=frame), patch(
                "src.preprocessing.build_or_load_tokens", return_value=(tokens, {})
            ):
                runpy.run_module("src.word2vec_lr", run_name="__main__", alter_sys=True)
        """)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", producer], cwd=directory,
                env={**os.environ, "PYTHONPATH": str(root)},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            loaded = Word2Vec.load(str(Path(directory) / word2vec_lr.MODEL_PATH))
        expected = word2vec_lr.train_word2vec([["solar", "panel"], ["gene", "cell"]] * 8)
        self.assertEqual(loaded.wv.index_to_key, expected.wv.index_to_key)
        np.testing.assert_array_equal(loaded.wv.vectors, expected.wv.vectors)

    def test_cache_reused_and_invalidated_when_train_tokens_change(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            info_path = Path(directory) / "model.json"
            params = {
                "vector_size": 4,
                "window": 2,
                "min_count": 1,
                "sg": 1,
                "epochs": 2,
            }
            original_train = word2vec_lr.train_word2vec

            with patch.object(word2vec_lr, "MODEL_PATH", model_path), \
                 patch.object(word2vec_lr, "MODEL_INFO", info_path), \
                 patch.object(word2vec_lr, "W2V_PARAMS", params), \
                 patch.object(word2vec_lr, "train_word2vec",
                              wraps=original_train) as train:
                tokens = [["alpha", "beta"], ["beta", "gamma"]]
                changed = [["alpha", "beta"], ["beta", "delta"]]

                _, first_info, _ = word2vec_lr.load_or_train(
                    tokens, {"source": "synthetic"}, verbose=False
                )
                word2vec_lr.load_or_train(
                    tokens, {"source": "synthetic"}, verbose=False
                )
                self.assertEqual(train.call_count, 1)

                _, changed_info, _ = word2vec_lr.load_or_train(
                    changed, {"source": "synthetic"}, verbose=False
                )
                self.assertEqual(train.call_count, 2)
                self.assertNotEqual(
                    first_info["train_tokens_sha256"],
                    changed_info["train_tokens_sha256"],
                )

    def test_main_sends_only_train_and_val_to_tokenizer(self):
        projects = pd.DataFrame({
            "projectID": [1, 2, 3],
            "summary": ["texto train", "texto val", "texto test"],
            "split": ["train", "val", "test"],
        })

        def check_input(project_ids, summaries, *args, **kwargs):
            self.assertEqual(list(project_ids), ["1", "2"])
            self.assertEqual(list(summaries), ["texto train", "texto val"])
            raise StopAfterCheckingTokens

        with patch("src.load_splits.load_splits", return_value=projects), \
             patch("src.preprocessing.build_or_load_tokens",
                   side_effect=check_input) as tokenizer, \
             patch.object(sys, "argv", ["src.word2vec_lr", "--quick"]):
            with self.assertRaises(StopAfterCheckingTokens):
                word2vec_lr.main()
            tokenizer.assert_called_once()
