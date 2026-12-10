"""Pruebas sintéticas de los scripts de inferencia y evaluación final (sin tocar test real)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.infer_finetuning_test import build_predictions_frame, verify_exact_reference
from src.infer_linear_test import FROZEN_LINEAR_SPECS, fit_and_predict_linear_models
from src.run_final_test_evaluation import FINAL_TEST_MODELS, evaluate_all_test_predictions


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

            self.assertEqual(len(out["summary_df"]), len(FINAL_TEST_MODELS))
            self.assertEqual(len(out["bootstrap_df"]), 3)
            self.assertEqual(out["l2_error_summary"]["total_errors"], 0)
            ft_row = out["summary_df"].set_index("model_key").loc["finetuning_l2"]
            self.assertAlmostEqual(float(ft_row["macro_f1"]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()