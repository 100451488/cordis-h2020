"""Pruebas con CSV inventados: no utilizan el corpus ni el test real."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.check_final_readiness import check_all, main, verify_prediction_csv
from src.collect_final_provenance import classical_fragment, collect_records, prediction_paths
from src.run_final_test_evaluation import FINAL_TEST_MODELS, SPLIT_SHA, sha256_file


class FinalReadinessTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = prediction_paths(self.root)
        self.records = {}
        self.ids = {"01", "02", "03"}
        self.labels = {1: ["11", "12"], 2: ["101", "102"]}
        for spec in FINAL_TEST_MODELS:
            key, level = spec["model_key"], spec["level"]
            pd.DataFrame({
                "projectID": ["03", "01", "02"],
                f"pred_label_code_l{level}": [self.labels[level][0]] * 3,
            }).to_csv(self.paths[key], index=False)
            self.records[key] = {"inference_commit": "a" * 40,
                                 "prediction_sha256": sha256_file(self.paths[key])}
            if key.startswith(("finetuning_", "mlp_")):
                self.records[key]["checkpoint_sha256"] = "b" * 64

    def test_complete_reordered_ids_and_provenance(self):
        keys = list(self.records)
        merged = collect_records([{k: self.records[k] for k in keys[:6]},
                                  {k: self.records[k] for k in keys[6:]}], self.paths)
        counts, verified = check_all(self.paths, merged, self.ids, self.labels)
        self.assertEqual(len(counts), 16)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(verified, self.records)

    def test_duplicate_producer_and_missing_model_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicados"):
            collect_records([self.records, self.records], self.paths)
        with self.assertRaisesRegex(ValueError, "incompleta"):
            collect_records([{"baseline_l1": self.records["baseline_l1"]}], self.paths)

    def test_hash_mismatch_rejected(self):
        self.paths["baseline_l1"].write_text("contenido cambiado", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            collect_records([self.records], self.paths)

    def test_invalid_csv_rejected(self):
        path = self.paths["baseline_l1"]
        for ids, codes in [
            (["01", "01", "02"], ["11"] * 3),
            (["01", "02", "99"], ["11"] * 3),
            (["01", "02", "03"], ["11", "11", "99"]),
            (["01", "02", ""], ["11"] * 3),
        ]:
            with self.subTest(ids=ids, codes=codes):
                pd.DataFrame({"projectID": ids, "pred_label_code_l1": codes}).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    verify_prediction_csv(path, 1, self.ids, self.labels[1])

    def test_classical_adapter_requires_validated_test_manifest(self):
        key = "baseline_l1"
        audit = {"partition": "test", "test_used": True, "split_sha256": SPLIT_SHA,
                 "commit": "a" * 40, "prediction_sha256": {key: self.records[key]["prediction_sha256"]},
                 "validation": {key: {"metrics": {"macro_f1": 0.1},
                                     "exact_reference_verified": False, "reference_sha256": None}}}
        self.assertEqual(classical_fragment(audit), {key: self.records[key]})
        audit["partition"] = "val"
        with self.assertRaises(ValueError):
            classical_fragment(audit)

    def test_inventory_does_not_open_predictions_or_assignments(self):
        with patch("sys.argv", ["check_final_readiness", "--predictions-dir", str(self.root)]):
            with patch("pandas.read_csv", side_effect=AssertionError("Lectura prohibida")):
                main()

    def test_verify_requires_agreement(self):
        with patch("sys.argv", ["check_final_readiness", "--verify", "--predictions-dir", str(self.root)]):
            with self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)
