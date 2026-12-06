"""Comprueba las dos rutas L1 y la reutilización del corpus contextual."""
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src import context_lr, word2vec_lr


class DenseLevelTests(unittest.TestCase):
    def test_context_cache_checks_summaries_and_order(self):
        frame = pd.DataFrame({"projectID": ["1", "2"], "summary": ["alpha", "beta"]})
        transformers = MagicMock(__version__="synthetic")
        transformers.AutoModel.from_pretrained.return_value.config._commit_hash = "synthetic"
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules, transformers=transformers), \
             patch.object(context_lr, "extract_frozen_embeddings", return_value=np.ones((2, 4))), \
             patch.object(context_lr, "compute_token_stats", return_value={}):
            cache = Path(tmp) / "embeddings.npz"
            for train, cached in [(frame, False), (frame, True),
                                  (frame.iloc[::-1], False),
                                  (frame.iloc[::-1].assign(summary="changed"), False)]:
                *_, meta = context_lr.load_or_extract_embeddings(train, frame, cache_path=cache)
                self.assertEqual(meta["cached"], cached)

    def test_cli_writes_predictions_at_the_selected_level(self):
        rows = []
        for i in range(25):
            split = "train" if i < 16 else "val" if i < 24 else "test"
            rows.append((i, split, "alpha beta", str(21 + i % 2), str(33 + i % 4)))
        frame = pd.DataFrame(rows, columns=["projectID", "split", "summary",
                                             "label_code_l1", "label_code_l2"])
        for level in (1, 2):
            frame[f"label_name_l{level}"] = frame[f"label_code_l{level}"]
        x = np.eye(4)[np.arange(24) % 4]
        meta = {"transformers_version": "synthetic"}
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), \
             patch("src.load_splits.load_splits", return_value=frame), \
             patch.object(context_lr, "load_or_extract_embeddings",
                          return_value=(x[:16], x[16:], pd.DataFrame(), meta)), \
             patch("src.preprocessing.build_or_load_tokens",
                   return_value=({str(i): ["alpha", "beta", "term" + str(i % 4), "term" + str(i % 4)] for i in range(24)}, {})):
            for module, prefix in [(context_lr, "context_lr"), (word2vec_lr, "w2v_lr")]:
                for level in (2, 1):
                    args = [] if level == 2 else ["--level", "1"]
                    with patch("sys.argv", ["model", *args]):
                        module.main()
                    stem = prefix if level == 2 else prefix + "_l1"
                    pred = pd.read_csv(f"results/predictions/{stem}_val.csv", dtype=str)
                    self.assertEqual(pred.columns.tolist(), ["projectID", f"pred_label_code_l{level}"])
                    self.assertEqual(pred.projectID.tolist(), list(map(str, range(16, 24))))
                    self.assertTrue(set(pred.iloc[:, 1]) <= set(frame[f"label_code_l{level}"]))
                    run = json.loads(Path(f"results/runs/{stem}_run.json").read_text())
                    self.assertEqual(run["label_level"], level)
