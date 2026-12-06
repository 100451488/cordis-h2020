"""Embeddings contextuales congelados + regresión logística (T08).

Protocolo:
- Usa el campo `summary` original sin preprocesamiento externo.
- Modelo por defecto: `distilbert/distilbert-base-uncased` (congelado, `eval()`,
  sin gradientes).
- Pooling por media con máscara excluyendo tokens especiales (`special_tokens_mask`).
- Registra longitud en tokens y tasa de truncamiento (`max_length=512`).
- Ajusta `StandardScaler` y `LogisticRegression` EXCLUSIVAMENTE con `train`,
  seleccionando por `macro-F1` en `val` (sin tocar `test`).

Uso desde la raíz del proyecto:
    python -m src.context_lr            # extracción + búsqueda en val
    python -m src.context_lr --quick    # prueba corta sobre muestra pequeña
    python -m src.context_lr --force    # permite sobrescribir resultados
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 512
LR_TOL = 1e-6
LR_MAX_ITER = 5000
N_THREADS = 1

GRID = {
    "scaler": ["standard", "l2_only"],
    "class_weight": [None, "balanced"],
    "C": [0.1, 1.0, 10.0, 100.0],
}

QUICK_GRID = {
    "scaler": ["standard"],
    "class_weight": [None, "balanced"],
    "C": [1.0],
}

CACHE_FILE = Path("artifacts/context_distilbert/v2/embeddings_train_val.npz")
TABLE_TOKENS = Path("results/tables/context_token_stats.csv")
TABLE_SEARCH = Path("results/tables/context_lr_validation_search.csv")
TABLE_PER_CLASS = Path("results/tables/context_lr_best_per_class_val.csv")
RUN_LOG = Path("results/runs/context_lr_run.json")
PRED_VAL = Path("results/predictions/context_lr_val.csv")


def masked_mean_pooling(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calcula la media de hidden states excluyendo padding y tokens especiales."""
    mask = attention_mask.to(dtype=last_hidden_state.dtype)
    if special_tokens_mask is not None:
        content_mask = mask * (1.0 - special_tokens_mask.to(dtype=last_hidden_state.dtype))
        # Si algún texto solo tuviera tokens especiales, usar attention_mask como respaldo.
        has_content = content_mask.sum(dim=1, keepdim=True) > 0
        mask = torch.where(has_content, content_mask, mask)

    weights = mask.unsqueeze(-1)
    summed = (last_hidden_state * weights).sum(dim=1)
    denom = weights.sum(dim=1).clamp(min=1e-9)
    return summed / denom


def compute_token_stats(texts: list[str], tokenizer, max_length: int = MAX_LENGTH) -> dict:
    """Mide longitud real en tokens y porcentaje truncado al superar max_length."""
    lengths = []
    for start in range(0, len(texts), 256):
        batch = texts[start : start + 256]
        encoded = tokenizer(
            batch,
            truncation=False,
            padding=False,
            add_special_tokens=True,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])

    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "n_docs": int(len(arr)),
        "min_tokens": int(arr.min()),
        "p50_tokens": float(np.quantile(arr, 0.50)),
        "p90_tokens": float(np.quantile(arr, 0.90)),
        "p95_tokens": float(np.quantile(arr, 0.95)),
        "p99_tokens": float(np.quantile(arr, 0.99)),
        "max_tokens": int(arr.max()),
        "mean_tokens": round(float(arr.mean()), 2),
        "truncated_count": int((arr > max_length).sum()),
        "truncated_pct": round(float((arr > max_length).mean() * 100.0), 4),
    }


def extract_frozen_embeddings(
    texts: list[str],
    tokenizer,
    model,
    max_length: int = MAX_LENGTH,
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Extrae embeddings congelados (eval, sin gradientes) con masked mean pooling."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            special_mask = encoded.pop("special_tokens_mask").to(dev)
            inputs = {k: v.to(dev) for k, v in encoded.items()}
            outputs = model(**inputs)
            pooled = masked_mean_pooling(
                outputs.last_hidden_state,
                inputs["attention_mask"],
                special_mask,
            )
            chunks.append(pooled.cpu().numpy().astype(np.float32))

    return np.vstack(chunks) if chunks else np.empty((0, 0), dtype=np.float32)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-12)).astype(np.float32)


def prepare_features(
    X_train: np.ndarray, X_val: np.ndarray, scaler_mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica normalización L2 o StandardScaler ajustado EXCLUSIVAMENTE con train."""
    if scaler_mode == "l2_only":
        return l2_normalize_rows(X_train), l2_normalize_rows(X_val)
    if scaler_mode == "standard":
        scaler = StandardScaler()
        return (
            scaler.fit_transform(X_train).astype(np.float32),
            scaler.transform(X_val).astype(np.float32),
        )
    raise ValueError(f"Modo de escalado no reconocido: {scaler_mode}")


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def per_class_table(y_true, y_pred, labels, names, level=2) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame(
        {
            f"label_code_l{level}": labels,
            f"label_name_l{level}": [names[code] for code in labels],
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


def run_lr_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    grid: dict,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Busca hiperparámetros de LR sobre embeddings y selecciona por macro-F1 de val."""
    rows = []
    best = None
    scaled_cache = {}

    for scaler_mode in grid["scaler"]:
        scaled_cache[scaler_mode] = prepare_features(X_train, X_val, scaler_mode)

    combos = list(
        itertools.product(grid["scaler"], grid["class_weight"], grid["C"])
    )
    for idx, (scaler_mode, class_weight, c_val) in enumerate(combos, start=1):
        X_tr, X_va = scaled_cache[scaler_mode]
        t0 = time.perf_counter()
        with threadpool_limits(limits=N_THREADS):
            clf = LogisticRegression(
                C=c_val,
                class_weight=class_weight,
                tol=LR_TOL,
                max_iter=LR_MAX_ITER,
                random_state=SEED,
            )
            clf.fit(X_tr, y_train)
            y_pred = clf.predict(X_va)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_predictions(y_val, y_pred)

        row = {
            "scaler": scaler_mode,
            "class_weight": str(class_weight),
            "C": float(c_val),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "n_iter": int(np.max(clf.n_iter_)),
            "fit_seconds": round(elapsed, 2),
        }
        rows.append(row)

        if verbose:
            print(
                f"[{idx}/{len(combos)}] scaler={scaler_mode} "
                f"weight={class_weight} C={c_val} -> "
                f"macro-F1={metrics['macro_f1']:.4f}, acc={metrics['accuracy']:.4f} "
                f"({elapsed:.1f}s)"
            )

        if best is None or row["macro_f1"] > best["row"]["macro_f1"]:
            best = {"row": row, "y_pred": y_pred}

    return pd.DataFrame(rows), best


def load_or_extract_embeddings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str = MODEL_NAME,
    max_length: int = MAX_LENGTH,
    batch_size: int = 32,
    cache_path: Path = CACHE_FILE,
    force_extract: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """Carga embeddings en caché si coinciden los IDs, o los extrae con DistilBERT."""
    from src.preprocessing import _ids_fingerprint

    train_ids = train_df["projectID"].to_numpy(dtype=str)
    val_ids = val_df["projectID"].to_numpy(dtype=str)

    train_texts = train_df["summary"].fillna("").astype(str).tolist()
    val_texts = val_df["summary"].fillna("").astype(str).tolist()
    train_hash = _ids_fingerprint(train_ids, train_texts)
    val_hash = _ids_fingerprint(val_ids, val_texts)
    if cache_path.is_file() and not force_extract:
        with np.load(cache_path, allow_pickle=False) as data:
            if (
                "train_sha256" in data and "val_sha256" in data
                and str(data["train_sha256"]) == train_hash and str(data["val_sha256"]) == val_hash
                and np.array_equal(data["train_ids"].astype(str), train_ids)
                and np.array_equal(data["val_ids"].astype(str), val_ids)
                and str(data["model_name"]) == model_name
                and int(data["max_length"]) == max_length
            ):
                token_stats = pd.DataFrame(json.loads(str(data["token_stats_json"])))
                meta = {
                    "cached": True,
                    "transformers_version": str(data["transformers_version"]),
                    "device": str(data["device"]),
                    "embedding_dim": int(data["X_train"].shape[1]),
                    "revision": str(data["revision"]),
                }
                return data["X_train"], data["X_val"], token_stats, meta

    from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    revision = str(getattr(model.config, "_commit_hash", "unknown"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    stats_train = {"split": "train", **compute_token_stats(train_texts, tokenizer, max_length)}
    stats_val = {"split": "val", **compute_token_stats(val_texts, tokenizer, max_length)}
    token_stats = pd.DataFrame([stats_train, stats_val])

    t0 = time.perf_counter()
    X_train = extract_frozen_embeddings(
        train_texts, tokenizer, model, max_length=max_length, batch_size=batch_size, device=device
    )
    X_val = extract_frozen_embeddings(
        val_texts, tokenizer, model, max_length=max_length, batch_size=batch_size, device=device
    )
    extract_seconds = round(time.perf_counter() - t0, 2)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        train_sha256=train_hash,
        val_sha256=val_hash,
        transformers_version=transformers_version,
        train_ids=train_ids,
        val_ids=val_ids,
        X_train=X_train,
        X_val=X_val,
        model_name=model_name,
        max_length=max_length,
        device=device,
        revision=revision,
        token_stats_json=token_stats.to_json(orient="records"),
    )

    meta = {
        "cached": False,
        "transformers_version": transformers_version,
        "device": device,
        "embedding_dim": int(X_train.shape[1]),
        "revision": revision,
        "extract_seconds": extract_seconds,
    }
    return X_train, X_val, token_stats, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Prueba corta sobre 400 train / 150 val.")
    parser.add_argument("--force", action="store_true", help="Sobrescribe resultados existentes.")
    parser.add_argument("--force-extract", action="store_true", help="Reextrae embeddings ignorando caché.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--level", type=int, choices=(1, 2), default=2,
                        help="Nivel de la etiqueta EuroSciVoc.")
    args = parser.parse_args()
    code_column = f"label_code_l{args.level}"
    name_column = f"label_name_l{args.level}"

    table_search, table_per_class = TABLE_SEARCH, TABLE_PER_CLASS
    table_tokens, run_log, pred_val = TABLE_TOKENS, RUN_LOG, PRED_VAL
    if args.level == 1:
        table_search = Path("results/tables/context_lr_l1_validation_search.csv")
        table_per_class = Path("results/tables/context_lr_l1_best_per_class_val.csv")
        table_tokens = Path("results/tables/context_l1_token_stats.csv")
        run_log = Path("results/runs/context_lr_l1_run.json")
        pred_val = Path("results/predictions/context_lr_l1_val.csv")
    outputs = [table_tokens, table_search, table_per_class, run_log, pred_val]
    if not args.quick and not args.force:
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise FileExistsError(
                "Ya existen resultados: " + ", ".join(existing) + ". Revísalos o usa --force."
            )

    from src.load_splits import load_splits

    split_df = load_splits()
    train_df = split_df[split_df["split"] == "train"].copy()
    val_df = split_df[split_df["split"] == "val"].copy()

    if args.quick:
        train_df = train_df.head(400).copy()
        val_df = val_df.head(150).copy()
        cache_path = Path("artifacts/context_distilbert/v2/embeddings_quick.npz")
    else:
        cache_path = CACHE_FILE

    X_train, X_val, token_stats, extract_meta = load_or_extract_embeddings(
        train_df,
        val_df,
        batch_size=args.batch_size,
        cache_path=cache_path,
        force_extract=args.force_extract,
    )

    y_train = train_df[code_column].astype(str).to_numpy()
    y_val = val_df[code_column].astype(str).to_numpy()

    print(f"Embeddings listos: train={X_train.shape}, val={X_val.shape}, meta={extract_meta}")
    print(token_stats.to_string(index=False))

    grid = QUICK_GRID if args.quick else GRID
    results, best = run_lr_search(X_train, y_train, X_val, y_val, grid)

    print("\nMEJOR CONFIGURACIÓN (macro-F1 de validación)")
    print(pd.Series(best["row"]).to_string())

    if args.quick:
        print("\nPrueba corta: no se guardan resultados definitivos.")
        return

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    token_stats.to_csv(table_tokens, index=False)
    results.to_csv(table_search, index=False)

    unique_labels = train_df.drop_duplicates(code_column)
    names = dict(
        zip(unique_labels[code_column].astype(str), unique_labels[name_column])
    )
    labels = sorted(set(y_train), key=lambda code: (len(code), code))
    per_class_table(y_val, best["y_pred"], labels, names, level=args.level).to_csv(
        table_per_class, index=False
    )

    pd.DataFrame(
        {
            "projectID": val_df["projectID"].astype(str).to_numpy(),
            f"pred_label_code_l{args.level}": best["y_pred"],
        }
    ).to_csv(pred_val, index=False)

    run_log.write_text(
        json.dumps(
            {
                "task": "T08 Contexto congelado + LR",
                "label_level": args.level,
                "selection": "max macro-F1 en validación",
                "test_used": False,
                "seed": SEED,
                "model_name": MODEL_NAME,
                "max_length": MAX_LENGTH,
                "pooling": "masked_mean_excluding_special_tokens",
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "extraction": extract_meta,
                "logistic_regression": {
                    "tol": LR_TOL,
                    "max_iter": LR_MAX_ITER,
                    "threads": N_THREADS,
                },
                "grid": {k: [str(v) for v in vals] for k, vals in GRID.items()},
                "best": best["row"],
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scipy": scipy.__version__,
                    "scikit_learn": sklearn.__version__,
                    "torch": torch.__version__,
                    "transformers": extract_meta["transformers_version"],
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nGuardado: {table_tokens}, {table_search}, {table_per_class}, {run_log}")
    print(f"Predicciones de validación (fuera de Git): {pred_val}")


if __name__ == "__main__":
    main()
