"""Pruebas sintéticas de los scripts de inferencia y evaluación final (sin tocar test real)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.infer_finetuning_test import build_predictions_frame, verify_exact_reference
from src.infer_linear_test import FROZEN_LINEAR_SPECS, fit_and_predict_linear_models
from src.run_final_test_evaluation import FINAL_TEST_MODELS, evaluate_all_test_predictions, build_output_tables, validate_provenance, sha256_file
from src.error_analysis import summarize_alternative_labels


def _make_synthetic_split_df():
    rows = []
    specs = [
        ("10", "21", "alpha", "health", "bio clinical therapy patient"),
        ("11", "21", "beta", "health", "vaccine genome cell clinical"),
        ("20", "23", "gamma", "natural", "quantum photon laser optics"),
        ("21", "23", "delta", "natural", "catalyst polymer molecule chemistry"),
    ]
    pid = 1
    for split, n_per_class in [("train", 12), ("val", 3), ("test", 4)]:
        for idx in range(n_per_class):
            for l2, l1, name2, name1, text in specs:
                rows.append(
                    {
                        "projectID": f"P{pid:04d}",
                        "split": split,
                        "summary": f"{text} project {idx}",
                        "summary_group": f"g_{split}_{idx}_{l2}",
                        "label_code_l2": l2,
                        "all_label_codes_l2": [l2],
                        "label_name_l2": name2,
                        "label_code_l1": l1,
                        "label_name_l1": name1,
                        "totalCost": 100000.0 * (1 + (pid % 5)) if pid % 7 != 0 else np.nan,
                        "ecMaxContribution": 80000.0 * (1 + (pid % 5)),
                        "startDate": "2018-01-01",
                        "endDate": "2020-01-01",
                        "coordinatorCountry": "ES" if l1 == "21" else ("DE" if split != "test" else "ZZ_NEW"),
                        "countryContr": "ES:50000;FR:0" if l1 == "21" else "DE:50000",
                        "fundingScheme": "RIA" if idx % 2 == 0 else "IA",
                    }
                )
                pid += 1
    df = pd.DataFrame(rows)
    tokens = {
        str(row["projectID"]): str(row["summary"]).lower().split()
        for _, row in df.iterrows()
    }
    return df, tokens


class TestInferencePipeline(unittest.TestCase):
    def test_linear_inference_fits_only_on_train_and_handles_unseen_categories(self):
        split_df, tokens = _make_synthetic_split_df()
        train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
        test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
        blind_test = test_df[[c for c in test_df.columns if not c.startswith("label_")]]

        results = fit_and_predict_linear_models(
            train_df, blind_test, tokens, min_df=1, max_df=1.0, verbose=False
        )
        self.assertEqual(set(results.keys()), set(FROZEN_LINEAR_SPECS.keys()))

        expected_ids = test_df["projectID"].astype(str).tolist()
        for key, res in results.items():
            level = FROZEN_LINEAR_SPECS[key]["level"]
            pred_df = res["predictions"]
            self.assertEqual(list(pred_df.columns), ["projectID", f"pred_label_code_l{level}"])
            self.assertEqual(pred_df["projectID"].tolist(), expected_ids)
            self.assertNotIn("metrics", res)

    def test_finetuning_helpers_and_exact_reference_verification(self):
        idx_to_code = ["10", "11", "20", "21"]
        pred_df = build_predictions_frame(["P1", "P2", "P3"], [0, 2, 1], idx_to_code, level=2)
        self.assertEqual(pred_df["pred_label_code_l2"].tolist(), ["10", "20", "11"])

        with tempfile.TemporaryDirectory() as tmp:
            ref_csv = Path(tmp) / "ref.csv"
            pred_df.to_csv(ref_csv, index=False)
            n_exact, total = verify_exact_reference(pred_df, ref_csv, level=2)
            self.assertEqual((n_exact, total), (3, 3))

            altered = pred_df.copy()
            altered.loc[1, "pred_label_code_l2"] = "21"
            n_exact2, total2 = verify_exact_reference(altered, ref_csv, level=2)
            self.assertEqual((n_exact2, total2), (2, 3))

    def test_final_test_evaluation_and_bootstraps_on_synthetic_data(self):
        split_df, tokens = _make_synthetic_split_df()
        train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
        test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

        linear_res = fit_and_predict_linear_models(
            train_df, test_df, tokens, min_df=1, max_df=1.0, verbose=False
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pred_paths = {}
            for key, res in linear_res.items():
                p = tmp_dir / f"{key}_test.csv"
                res["predictions"].to_csv(p, index=False)
                pred_paths[key] = p

            ft_l2_path = tmp_dir / "finetuning_l2_test.csv"
            pd.DataFrame(
                {"projectID": test_df["projectID"], "pred_label_code_l2": test_df["label_code_l2"]}
            ).to_csv(ft_l2_path, index=False)
            pred_paths["finetuning_l2"] = ft_l2_path

            ft_l1_path = tmp_dir / "finetuning_l1_test.csv"
            pd.DataFrame(
                {"projectID": test_df["projectID"], "pred_label_code_l1": test_df["label_code_l1"]}
            ).to_csv(ft_l1_path, index=False)
            pred_paths["finetuning_l1"] = ft_l1_path

            # Completar los modelos adicionales con predicciones sintéticas.
            for spec in FINAL_TEST_MODELS:
                key, level = spec["model_key"], spec["level"]
                if key not in pred_paths:
                    path = tmp_dir / spec["filename"]
                    pd.DataFrame({
                        "projectID": test_df["projectID"],
                        f"pred_label_code_l{level}": test_df[f"label_code_l{level}"],
                    }).iloc[::-1].to_csv(path, index=False)
                    pred_paths[key] = path

            labels_by_level = {1: ["21", "23"], 2: ["10", "11", "20", "21"]}
            names_by_level = {
                1: {"21": "health", "23": "natural"},
                2: {"10": "alpha", "11": "beta", "20": "gamma", "21": "delta"},
            }
            hierarchy = {"10": "21", "11": "21", "20": "23", "21": "23"}

            out = evaluate_all_test_predictions(
                split_df,
                labels_by_level,
                names_by_level,
                hierarchy,
                pred_paths,
                repetitions=50,
                seed=42,
            )

            self.assertEqual(len(FINAL_TEST_MODELS), 16)
            self.assertEqual(len(out["summary_df"]), len(FINAL_TEST_MODELS))
            self.assertEqual(len(out["confusion_tables"]), 16)
            self.assertEqual(out["projected_l1_metrics"]["macro_f1"], 1.0)
            self.assertEqual(int(out["alternative_labels"].iloc[0]["official_errors"]), 0)
            tables = build_output_tables(out)
            self.assertEqual(len(tables["test_summary_l1.csv"][0]), 5)
            self.assertEqual(len(tables["test_summary_l2.csv"][0]), 11)
            for _, (frame, _) in tables.items():
                self.assertNotIn("projectID", frame.columns)
            records = {
                k: {"inference_commit": "a" * 40, "prediction_sha256": sha256_file(p),
                    **({"checkpoint_sha256": "b" * 64} if k.startswith(("finetuning_", "mlp_")) else {})}
                for k, p in pred_paths.items()
            }
            self.assertEqual(len(validate_provenance(records, pred_paths)), 16)
            records["baseline_l1"]["prediction_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                validate_provenance(records, pred_paths)
            missing = dict(pred_paths)
            del missing["baseline_l1"]
            with self.assertRaisesRegex(ValueError, "baseline_l1"):
                evaluate_all_test_predictions(split_df, labels_by_level, names_by_level, hierarchy, missing, repetitions=10)
            # Un CSV con IDs duplicados debe fallar, no descartarlos.
            p = pred_paths["baseline_l1"]
            df = pd.read_csv(p)
            pd.concat([df, df.iloc[[0]]]).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                evaluate_all_test_predictions(split_df, labels_by_level, names_by_level, hierarchy, pred_paths, repetitions=10)
            self.assertEqual(len(out["bootstrap_df"]), 3)
            self.assertEqual(out["l2_error_summary"]["total_errors"], 0)
            ft_row = out["summary_df"].set_index("model_key").loc["finetuning_l2"]
            self.assertAlmostEqual(float(ft_row["macro_f1"]), 1.0, places=6)


    def test_alternative_label_audit_does_not_change_official_errors(self):
        truth = pd.Series(["10", "10", "20", "20"], index=["p1", "p2", "p3", "p4"])
        pred = pd.Series(["20", "10", "10", "20"], index=["p4", "p3", "p2", "p1"])
        # p1: error alternativo; p2: acierto; p3: error sin anotación; p4: acierto.
        all_codes = pd.Series([["10", "20"], ["10"], ["20"], ["20"]], index=truth.index)
        out = summarize_alternative_labels(truth, pred, all_codes, ["10", "20"])
        total = out.iloc[0]
        self.assertEqual(total["official_correct"], 2)
        self.assertEqual(total["official_errors"], 2)
        self.assertEqual(total["errors_matching_alternative"], 1)
        self.assertEqual(total["errors_not_matching_annotation"], 1)
        self.assertEqual(total["share_errors_matching_alternative"], 0.5)
        self.assertEqual(total["share_matching_any_annotation"], 0.75)
        with self.assertRaises(ValueError):
            summarize_alternative_labels(truth, pred, all_codes.iloc[:-1], ["10", "20"])

    def test_cli_requires_explicit_frozen_agreement(self):
        from unittest.mock import patch
        from src.run_final_test_evaluation import main
        with patch("sys.argv", ["run_final_test_evaluation"]):
            with self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)


# --- Pruebas unitarias de inferencia neuronal (fine-tuning L1/L2 y MLP) ---
import tempfile as _tempfile
import unittest as _unittest
from pathlib import Path as _Path

import numpy as _np
import scipy.sparse as _sp
import torch as _torch

from src.infer_finetuning_test import (
    build_predictions_frame as _build_predictions_frame,
    verify_exact_reference as _verify_exact_reference,
)
from src.infer_mlp_test import (
    RegularizedTextMLP as _RegularizedTextMLP,
    apply_dense_norm as _apply_dense_norm,
    load_mlp_checkpoint as _load_mlp_checkpoint,
    predict_mlp_indices as _predict_mlp_indices,
)
from src.models import TabularMLP as _TabularMLP


class TestNeuralInferencePipeline(_unittest.TestCase):
    def test_finetuning_helpers_and_exact_reference_verification(self):
        idx_to_code = ["10", "11", "20", "21"]
        pred_df = _build_predictions_frame(["P1", "P2", "P3"], [0, 2, 1], idx_to_code, level=2)
        self.assertEqual(pred_df["pred_label_code_l2"].tolist(), ["10", "20", "11"])

        with _tempfile.TemporaryDirectory() as tmp:
            ref_csv = _Path(tmp) / "ref.csv"
            pred_df.to_csv(ref_csv, index=False)
            n_exact, total = _verify_exact_reference(pred_df, ref_csv, level=2)
            self.assertEqual((n_exact, total), (3, 3))

            altered = pred_df.copy()
            altered.loc[1, "pred_label_code_l2"] = "21"
            n_exact2, total2 = _verify_exact_reference(altered, ref_csv, level=2)
            self.assertEqual((n_exact2, total2), (2, 3))

    def test_regularized_text_mlp_checkpoint_reload_and_sparse_inference(self):
        _torch.manual_seed(42)
        model = _RegularizedTextMLP(input_dim=20, num_classes=6, hidden_dim=16, dropout=0.6)
        model.eval()
        X_sparse = _sp.random(15, 20, density=0.3, format="csr", random_state=42, dtype=_np.float32)

        with _torch.no_grad():
            expected = model(_torch.from_numpy(X_sparse.toarray())).argmax(dim=1).numpy()

        with _tempfile.TemporaryDirectory() as tmp:
            ckpt = _Path(tmp) / "mlp_tfidf_best.pt"
            _torch.save(model.state_dict(), ckpt)
            reloaded = _load_mlp_checkpoint(ckpt, device="cpu")
            observed = _predict_mlp_indices(reloaded, X_sparse, batch_size=4, device="cpu")
            _np.testing.assert_array_equal(observed, expected)

    def test_tabular_mlp_checkpoint_reload_and_train_only_standardization(self):
        _torch.manual_seed(42)
        model = _TabularMLP(input_dim=12, num_classes=4, hidden_dims=(16, 8), dropout=0.35)
        model.eval()
        rng = _np.random.default_rng(42)
        X_train = rng.normal(loc=5.0, scale=2.0, size=(30, 12)).astype(_np.float32)
        X_eval = rng.normal(loc=5.0, scale=2.0, size=(10, 12)).astype(_np.float32)

        _, X_eval_std = _apply_dense_norm(X_train, X_eval, "std")
        with _torch.no_grad():
            expected = model(_torch.from_numpy(X_eval_std)).argmax(dim=1).numpy()

        with _tempfile.TemporaryDirectory() as tmp:
            ckpt = _Path(tmp) / "mlp_ctx_best.pt"
            _torch.save({"model_state_dict": model.state_dict()}, ckpt)
            reloaded = _load_mlp_checkpoint(ckpt, device="cpu")
            observed = _predict_mlp_indices(reloaded, X_eval_std, batch_size=3, device="cpu")
            _np.testing.assert_array_equal(observed, expected)


if __name__ == "__main__":
    _unittest.main()
