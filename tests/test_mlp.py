import numpy as np
import scipy.sparse as sp
from sklearn.datasets import make_classification
import torch
from torch import nn

from src.models import (
    RegularizedTextMLP,
    TabularMLP,
    compute_smoothed_class_weights,
    evaluate_mlp,
    train_mlp,
)


def _synthetic_dataset(
    n_samples: int = 400,
    n_features: int = 60,
    n_classes: int = 39,
    sparse: bool = False,
):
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
        X_tr,
        y_tr,
        X_va,
        y_va,
        num_classes=39,
        hidden_dims=(128, 64),
        lr=5e-3,
        batch_size=32,
        epochs=15,
        seed=42,
        checkpoint_path=ckpt,
    )

    assert ckpt.is_file()
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"]
    final_eval = evaluate_mlp(model, X_va, y_va, nn.CrossEntropyLoss(), batch_size=32)
    assert np.isclose(final_eval["macro_f1"], summary["best_val_macro_f1"], atol=1e-6)


def test_train_mlp_sparse_tfidf_like():
    X_tr, y_tr, X_va, y_va = _synthetic_dataset(sparse=True)
    model, summary = train_mlp(
        X_tr,
        y_tr,
        X_va,
        y_va,
        num_classes=39,
        hidden_dims=(64,),
        lr=5e-3,
        batch_size=32,
        epochs=8,
        seed=42,
    )
    assert 1 <= summary["best_epoch"] <= 8
    assert summary["best_val_macro_f1"] > 0.0


def test_train_mlp_with_weights_label_smoothing_and_cosine_scheduler():
    X_tr, y_tr, X_va, y_va = _synthetic_dataset(
        n_samples=360, n_features=48, n_classes=6, sparse=True
    )
    # Desbalancear intencionadamente y_tr
    y_tr[:120] = 0
    weights = compute_smoothed_class_weights(y_tr, num_classes=6, power=0.5)
    assert weights.shape == (6,)
    assert np.isclose(float(weights.mean().item()), 1.0, atol=1e-5)
    assert float(weights[0]) < float(weights[5])

    custom_net = RegularizedTextMLP(input_dim=48, num_classes=6, hidden_dim=64, dropout=0.3)
    model, summary = train_mlp(
        X_tr,
        y_tr,
        X_va,
        y_va,
        num_classes=6,
        lr=5e-3,
        weight_decay=1e-2,
        batch_size=32,
        epochs=10,
        seed=42,
        weight_power=0.5,
        label_smoothing=0.05,
        use_cosine_scheduler=True,
        model=custom_net,
    )

    assert isinstance(model, RegularizedTextMLP)
    assert 1 <= summary["best_epoch"] <= 10
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"]
    assert summary["best_val_macro_f1"] > 0.0


def test_evaluate_mlp_weighted_loss_invariant_to_batch_size():
    X_tr, y_tr, X_va, y_va = _synthetic_dataset(
        n_samples=200, n_features=32, n_classes=6, sparse=False
    )
    y_tr[:60] = 0
    cls_weights = compute_smoothed_class_weights(y_tr, num_classes=6, power=0.5)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)

    model = TabularMLP(input_dim=32, num_classes=6, hidden_dims=(32,), dropout=0.0)
    res_bs7 = evaluate_mlp(model, X_va, y_va, criterion, batch_size=7, device="cpu")
    res_bs64 = evaluate_mlp(model, X_va, y_va, criterion, batch_size=64, device="cpu")
    res_full = evaluate_mlp(model, X_va, y_va, criterion, batch_size=len(y_va), device="cpu")

    assert np.isclose(res_bs7["loss"], res_full["loss"], atol=1e-6)
    assert np.isclose(res_bs64["loss"], res_full["loss"], atol=1e-6)
    assert np.array_equal(res_bs7["y_pred"], res_full["y_pred"])
