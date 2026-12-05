import numpy as np
import scipy.sparse as sp
from sklearn.datasets import make_classification
import torch
from torch import nn

from src.models import TabularMLP, evaluate_mlp, train_mlp


def _synthetic_dataset(n_samples: int = 400, n_features: int = 60, n_classes: int = 39, sparse: bool = False):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=30,
        n_redundant=10,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=42,
    )
    X = X.astype(np.float32)
    split = int(0.75 * n_samples)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]
    if sparse:
        X_tr = sp.csr_matrix(np.maximum(X_tr, 0.0))
        X_va = sp.csr_matrix(np.maximum(X_va, 0.0))
    return X_tr, y_tr, X_va, y_va


def test_mlp_outputs_raw_logits():
    model = TabularMLP(input_dim=32, num_classes=39, hidden_dims=(64, 32), dropout=0.1)
    x = torch.randn(16, 32)
    logits = model(x)
    assert logits.shape == (16, 39)
    assert not torch.allclose(logits.sum(dim=1), torch.ones(16), atol=1e-3)


def test_train_mlp_dense_and_restores_best_checkpoint(tmp_path):
    X_tr, y_tr, X_va, y_va = _synthetic_dataset(sparse=False)
    ckpt = tmp_path / "best_mlp.pt"

    model, summary = train_mlp(
        X_tr, y_tr, X_va, y_va,
        num_classes=39, hidden_dims=(128, 64),
        lr=5e-3, batch_size=32, epochs=15, seed=42,
        checkpoint_path=ckpt,
    )

    assert ckpt.is_file()
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"]
    final_eval = evaluate_mlp(model, X_va, y_va, nn.CrossEntropyLoss(), batch_size=32)
    assert np.isclose(final_eval["macro_f1"], summary["best_val_macro_f1"], atol=1e-6)


def test_train_mlp_sparse_tfidf_like():
    X_tr, y_tr, X_va, y_va = _synthetic_dataset(sparse=True)
    model, summary = train_mlp(
        X_tr, y_tr, X_va, y_va,
        num_classes=39, hidden_dims=(64,),
        lr=5e-3, batch_size=32, epochs=8, seed=42,
    )
    assert 1 <= summary["best_epoch"] <= 8
    assert summary["best_val_macro_f1"] > 0.0
