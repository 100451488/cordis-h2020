import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.report_artifacts import collect_validation_summary, generate_validation_figures


class ReportArtifactsTests(unittest.TestCase):
    def test_collect_validation_summary_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            tables = root / "tables"
            figs = root / "figures"
            runs.mkdir()
            tables.mkdir()

            (runs / "tfidf_lr_run.json").write_text(
                json.dumps({"best": {"macro_f1": 0.398, "accuracy": 0.5295}}),
                encoding="utf-8",
            )
            (runs / "finetuning_l1_run.json").write_text(
                json.dumps({"best_config": {"val_macro_f1": 0.6673, "val_accuracy": 0.7147}}),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {"modality": "text_only", "macro_f1": 0.3986},
                    {"modality": "metadata_only", "macro_f1": 0.0635},
                    {"modality": "text_plus_metadata", "macro_f1": 0.3893},
                ]
            ).to_csv(tables / "extension_modality_comparison_val.csv", index=False)

            summary = collect_validation_summary(runs)
            self.assertIn("TF-IDF + LR", set(summary["model"]))
            self.assertIn("DistilBERT Fine-tuning (L1)", set(summary["model"]))

            generated = generate_validation_figures(summary, tables, figs)
            self.assertEqual(len(generated), 2)
            for p in generated:
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
