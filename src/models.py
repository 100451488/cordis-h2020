from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn


class TabularMLP(nn.Module):
    """Red densa multicapa que devuelve logits crudos (sin softmax)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 39,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RegularizedTextMLP(nn.Module):
    """MLP regularizada para representaciones dispersas de alta dimensión (TF-IDF)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 39,
        hidden_dim: int = 256,
        dropout: float = 0.55,
        input_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(input_dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_smoothed_class_weights(
    y: np.ndarray,
    num_classes: int = 39,
    power: float = 0.5,
) -> torch.Tensor:
    """Calcula pesos por clase suavizados (N / (K * n_c))^power normalizados a media 1."""
    if power == 0.0:
        return torch.ones(num_classes, dtype=torch.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    counts = np.bincount(y_arr, minlength=num_classes).astype(np.float64)
    weights = (len(y_arr) / (num_classes * np.maximum(counts, 1.0))) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _extract_batch(
    X: np.ndarray | sp.spmatrix, indices: np.ndarray, device: torch.device
) -> torch.Tensor:
    """Extrae un minibatch y lo densifica solo en memoria si viene en formato sparse."""
    batch = X[indices]
    if sp.issparse(batch):
        batch = batch.toarray()
    return torch.as_tensor(batch, dtype=torch.float32, device=device)


def evaluate_mlp(
    model: nn.Module,
    X: np.ndarray | sp.spmatrix,
    y: np.ndarray,
    criterion: nn.Module,
    batch_size: int = 256,
    device: torch.device | str | None = None,
) -> dict[str, float | np.ndarray]:
    """Evalúa loss (invariante al tamaño de lote), accuracy y macro-F1 global."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()

    n_samples = X.shape[0]
    weighted_loss_sum = 0.0
    total_weight = 0.0
    all_preds: list[np.ndarray] = []
    crit_weights = getattr(criterion, "weight", None)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            idx = np.arange(start, min(start + batch_size, n_samples))
            xb = _extract_batch(X, idx, dev)
            yb = torch.as_tensor(y[idx], dtype=torch.long, device=dev)

            logits = model(xb)
            loss = criterion(logits, yb)

            if crit_weights is not None:
                batch_w = float(crit_weights[yb].sum().item())
            else:
                batch_w = float(len(idx))

            weighted_loss_sum += float(loss.item()) * batch_w
            total_weight += batch_w
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)

    y_pred = np.concatenate(all_preds, axis=0)
    return {
        "loss": weighted_loss_sum / max(total_weight, 1e-12),
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(
            f1_score(
                y,
                y_pred,
                labels=np.arange(logits.shape[1]),
                average="macro",
                zero_division=0,
            )
        ),
        "y_pred": y_pred,
    }


def train_mlp(
    X_train: np.ndarray | sp.spmatrix,
    y_train: np.ndarray,
    X_val: np.ndarray | sp.spmatrix,
    y_val: np.ndarray,
    num_classes: int = 39,
    hidden_dims: Sequence[int] = (256, 128),
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    epochs: int = 20,
    seed: int = 42,
    device: torch.device | str | None = None,
    checkpoint_path: str | Path | None = None,
    weight_power: float = 0.0,
    label_smoothing: float = 0.0,
    use_cosine_scheduler: bool = False,
    model: nn.Module | None = None,
) -> tuple[nn.Module, dict]:
    """Entrena una MLP multiclase y restaura el mejor checkpoint por macro-F1 en validación.

    Mantiene retrocompatibilidad completa con la firma original e incorpora soporte opcional
    para pesos por clase suavizados (`weight_power`), `label_smoothing`, planificador coseno
    (`use_cosine_scheduler`) y arquitectura personalizada (`model`).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    y_train_arr = np.asarray(y_train, dtype=np.int64)
    y_val_arr = np.asarray(y_val, dtype=np.int64)

    if model is None:
        net: nn.Module = TabularMLP(
            input_dim=X_train.shape[1],
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ).to(dev)
    else:
        net = model.to(dev)

    cls_weights = (
        compute_smoothed_class_weights(
            y_train_arr, num_classes=num_classes, power=weight_power
        ).to(dev)
        if weight_power > 0.0
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_cosine_scheduler
        else None
    )

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = copy.deepcopy(net.state_dict())
    history: list[dict[str, float | int]] = []

    n_train = X_train.shape[0]
    if n_train < 2:
        raise ValueError("Se necesitan al menos dos proyectos de entrenamiento.")
    if batch_size < 2:
        raise ValueError("batch_size debe ser al menos 2 para BatchNorm.")

    for epoch in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n_train)
        running_weighted_loss = 0.0
        running_weight_denom = 0.0

        # Mantener lotes de al menos dos y próximos a batch_size.
        requested_batches = (n_train + batch_size - 1) // batch_size
        n_batches = min(requested_batches, n_train // 2)
        for idx in np.array_split(perm, n_batches):

            xb = _extract_batch(X_train, idx, dev)
            yb = torch.as_tensor(y_train_arr[idx], dtype=torch.long, device=dev)

            optimizer.zero_grad()
            logits = net(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_w = (
                float(cls_weights[yb].sum().item())
                if cls_weights is not None
                else float(len(idx))
            )
            running_weighted_loss += float(loss.item()) * batch_w
            running_weight_denom += batch_w

        if scheduler is not None:
            scheduler.step()

        train_loss = running_weighted_loss / max(running_weight_denom, 1e-12)
        val_metrics = evaluate_mlp(
            net, X_val, y_val_arr, criterion, batch_size=batch_size, device=dev
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
        }
        history.append(record)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)

    if checkpoint_path is not None:
        ckpt_file = Path(checkpoint_path)
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "input_dim": X_train.shape[1],
                "num_classes": num_classes,
                "hidden_dims": list(hidden_dims),
                "dropout": dropout,
                "weight_power": weight_power,
                "label_smoothing": label_smoothing,
                "use_cosine_scheduler": use_cosine_scheduler,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
            },
            ckpt_file,
        )

    return net, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
    }
