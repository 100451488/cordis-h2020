"""Entradas, selección y salidas por nivel en la búsqueda TF-IDF."""
import json
from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src import tfidf_lr


class TfidfLevelTests(unittest.TestCase):
    def test_direct_l1_and_default_l2_use_separate_outputs(self):
        rows = []
        for i in range(32):
            part = "train" if i < 24 else "val"
            topic = i % 4
            rows.append((i, part, f"root{topic // 2} topic{topic}",
                         str(21 + topic // 2), str(33 + topic)))
        rows.append((32, "test", "reserved", "21", "33"))
        data = pd.DataFrame(rows, columns=[
            "projectID", "split", "summary", "label_code_l1", "label_code_l2"
        ])
        for level in (1, 2):
            data[f"label_name_l{level}"] = "Group " + data[f"label_code_l{level}"]

        def tokens(ids, summaries):
            self.assertEqual(list(ids), [str(i) for i in range(32)])
            return dict(zip(ids, (s.split() for s in summaries))), {}

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            with patch("src.load_splits.load_splits", return_value=data), \
                 patch("src.preprocessing.build_or_load_tokens", side_effect=tokens):
                for level, args, prefix in [(2, [], "tfidf_lr"), (1, ["--level", "1"], "tfidf_lr_l1")]:
                    with patch("sys.argv", ["tfidf_lr", *args]):
                        tfidf_lr.main()
                    pred = pd.read_csv(f"results/predictions/{prefix}_val.csv", dtype=str)
                    self.assertEqual(pred.columns.tolist(), ["projectID", f"pred_label_code_l{level}"])
                    self.assertEqual(pred.projectID.tolist(), [str(i) for i in range(24, 32)])
                    self.assertEqual(pred.iloc[:, 1].tolist(),
                                     data.loc[data.split.eq("val"), f"label_code_l{level}"].tolist())
                    support = pd.read_csv(f"results/tables/{prefix}_best_per_class_val.csv")
                    self.assertIn(f"label_name_l{level}", support.columns)
                    self.assertEqual(support.support_val.sum(), 8)
                    search = pd.read_csv(f"results/tables/{prefix}_validation_search.csv")
                    self.assertEqual(len(search), 12)
                    run = json.loads(Path(f"results/runs/{prefix}_run.json").read_text())
                    self.assertEqual(run["label_level"], level)
                    self.assertEqual(run["provenance"]["label_level"], level)
                    self.assertEqual(run["best"]["val_macro_f1"], 1.0)
