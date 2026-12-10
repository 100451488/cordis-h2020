"""Pruebas sintéticas de inferencia reproducible para fine-tuning L1/L2 y las tres MLP."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.infer_finetuning_test import build_predictions_frame, verify_exact_reference
from src.infer_mlp_test import (
    RegularizedTextMLP,
    apply_dense_norm,
    load_mlp_checkpoint,
    predict_mlp_indices,
)
from src.models import TabularMLP


class TestInferencePipeline(unittest.TestCase):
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

    def test_regularized_text_mlp_checkpoint_reload_and_sparse_inference(self):
        torch.manual_seed(42)
        model = RegularizedTextMLP(input_dim=20, num_classes=6, hidden_dim=16, dropout=0.6)
        model.eval()
        X_sparse = sp.random(15, 20, density=0.3, format="csr", random_state=42, dtype=np.float32)

        with torch.no_grad():
            expected = model(torch.from_numpy(X_sparse.toarray())).argmax(dim=1).numpy()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "mlp_tfidf_best.pt"
            torch.save(model.state_dict(), ckpt)
            reloaded = load_mlp_checkpoint(ckpt, device="cpu")
            observed = predict_mlp_indices(reloaded, X_sparse, batch_size=4, device="cpu")
            np.testing.assert_array_equal(observed, expected)

    def test_tabular_mlp_checkpoint_reload_and_train_only_standardization(self):
        torch.manual_seed(42)
        model = TabularMLP(input_dim=12, num_classes=4, hidden_dims=(16, 8), dropout=0.35)
        model.eval()
        rng = np.random.default_rng(42)
        X_train = rng.normal(loc=5.0, scale=2.0, size=(30, 12)).astype(np.float32)
        X_eval = rng.normal(loc=5.0, scale=2.0, size=(10, 12)).astype(np.float32)

        _, X_eval_std = apply_dense_norm(X_train, X_eval, "std")
        with torch.no_grad():
            expected = model(torch.from_numpy(X_eval_std)).argmax(dim=1).numpy()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "mlp_ctx_best.pt"
            torch.save({"model_state_dict": model.state_dict()}, ckpt)
            reloaded = load_mlp_checkpoint(ckpt, device="cpu")
            observed = predict_mlp_indices(reloaded, X_eval_std, batch_size=3, device="cpu")
            np.testing.assert_array_equal(observed, expected)


if __name__ == "__main__":
    unittest.main()