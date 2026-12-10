"""Inferencia reproducible en validación o test para contexto congelado (L1 y L2).

Modelos congelados según DECISIONES.md y manifiestos de validación:
- context_lr_l2: DistilBERT congelado (masked mean, 768d) + l2_only + LR (C=100.0, class_weight=None) en L2.
- context_lr_l1: DistilBERT congelado (masked mean, 768d) + StandardScaler (train) + LR (C=1.0, class_weight=None) en L1.

Protocolo sin fuga:
- Los embeddings de `train` y del conjunto objetivo (`val` o `test`) se extraen con el
  encoder congelado (`eval()`, sin gradientes).
- `StandardScaler` y `LogisticRegression` se ajustan exclusivamente sobre `train`.
- Por defecto evalúa únicamente sobre `val` y verifica reproducibilidad contra los
  manifiestos congelados. Solo accede a `test` con `--partition test`.

Uso desde la raíz del proyecto:
    python -m src.infer_context_test --partition val
    python -m src.infer_context_test --partition test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.context_lr import (
    LR_MAX_ITER,
    LR_TOL,
    MAX_LENGTH,
    MODEL_NAME,
    N_THREADS,
    SEED,
    evaluate_predictions,
    extract_frozen_embeddings,
    prepare_features,
)

FROZEN_CONTEXT_SPECS = {
    "context_lr_l2": {
        "level": 2,
        "scaler": "l2_only",
        "class_weight": None,
        "C": 100.0,
        "expected_val_macro_f1": 0.300106,
    },
    "context_lr_l1": {
        "level": 1,
        "scaler": "standard",
        "class_weight": None,
        "C": 1.0,
        "expected_val_macro_f1": 0.581622,
    },
}

# Tolerancia de 1e-3 para absorber pequeñas diferencias float32 entre CPU y CUDA.
DEFAULT_TOL = 0.001


def fit_and_predict_context_models(
    X_train: np.ndarray,
    train_df: pd.DataFrame,
    X_eval: np.ndarray,
    eval_df: pd.DataFrame,
    *,
    models: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, dict]:
    """Ajusta los modelos de contexto congelado solo con `train_df` y predice en `eval_df`."""
    selected = list(FROZEN_CONTEXT_SPECS) if models is None else list(models)
    unknown = [m for m in selected if m not in FROZEN_CONTEXT_SPECS]
    if unknown:
        raise ValueError(f"Modelos desconocidos: {unknown}")

    eval_ids = eval_df["projectID"].astype(str).to_numpy()
    scaled_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    outputs: dict[str, dict] = {}

    for name in selected:
        spec = FROZEN_CONTEXT_SPECS[name]
        scaler_mode = spec["scaler"]
        if scaler_mode not in scaled_cache:
            scaled_cache[scaler_mode] = prepare_features(X_train, X_eval, scaler_mode)
        X_tr, X_ev = scaled_cache[scaler_mode]

        level = spec["level"]
        target_col = f"label_code_l{level}"
        pred_col = f"pred_label_code_l{level}"

        y_train = train_df[target_col].astype(str).to_numpy()
        y_eval = eval_df[target_col].astype(str).to_numpy()

        t0 = time.perf_counter()
        with threadpool_limits(limits=N_THREADS):
            clf = LogisticRegression(
                C=spec["C"],
                class_weight=spec["class_weight"],
                tol=LR_TOL,
                max_iter=LR_MAX_ITER,
                random_state=SEED,
            )
            clf.fit(X_tr, y_train)
            y_pred = clf.predict(X_ev)
        elapsed = time.perf_counter() - t0
        metrics = evaluate_predictions(y_eval, y_pred)

        if verbose:
            print(
                f"[{name}] level=L{level} scaler={scaler_mode} C={spec['C']} -> "
                f"macro-F1={metrics['macro_f1']:.6f}, acc={metrics['accuracy']:.6f} ({elapsed:.1f}s)"
            )

        pred_df = pd.DataFrame({"projectID": eval_ids, pred_col: y_pred})
        outputs[name] = {
            "level": level,
            "pred_column": pred_col,
            "predictions": pred_df,
            "metrics": metrics,
            "fit_seconds": round(elapsed, 2),
        }

    return outputs


def load_or_extract_partition_embeddings(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    partition: str,
    *,
    batch_size: int = 64,
    force_extract: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Carga embeddings en caché si coinciden los IDs, o los extrae con DistilBERT."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache_path = Path(f"artifacts/context_distilbert/embeddings_train_{partition}.npz")
    train_ids = train_df["projectID"].astype(str).to_numpy()
    eval_ids = eval_df["projectID"].astype(str).to_numpy()

    if cache_path.is_file() and not force_extract:
        data = np.load(cache_path, allow_pickle=True)
        eval_key = "val_ids" if "val_ids" in data else "eval_ids"
        x_eval_key = "X_val" if "X_val" in data else "X_eval"
        if (
            np.array_equal(data["train_ids"].astype(str), train_ids)
            and np.array_equal(data[eval_key].astype(str), eval_ids)
            and str(data["model_name"]) == MODEL_NAME
            and int(data["max_length"]) == MAX_LENGTH
        ):
            return (
                data["X_train"],
                data[x_eval_key],
                {"cached": True, "cache_path": str(cache_path)},
            )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_texts = train_df["summary"].fillna("").astype(str).tolist()
    eval_texts = eval_df["summary"].fillna("").astype(str).tolist()

    t0 = time.perf_counter()
    X_train = extract_frozen_embeddings(
        train_texts, tokenizer, model, max_length=MAX_LENGTH, batch_size=batch_size, device=device
    )
    X_eval = extract_frozen_embeddings(
        eval_texts, tokenizer, model, max_length=MAX_LENGTH, batch_size=batch_size, device=device
    )
    elapsed = round(time.perf_counter() - t0, 2)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        train_ids=train_ids.astype("U"),
        eval_ids=eval_ids.astype("U"),
        X_train=X_train,
        X_eval=X_eval,
        model_name=MODEL_NAME,
        max_length=MAX_LENGTH,
        device=device,
    )
    return X_train, X_eval, {"cached": False, "device": device, "extract_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=["val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--tol-check", type=float, default=DEFAULT_TOL)
    args = parser.parse_args()

    from src.load_splits import load_splits

    split_df = load_splits()
    train_df = split_df[split_df["split"] == "train"].copy()
    eval_df = split_df[split_df["split"] == args.partition].copy()

    X_train, X_eval, extract_meta = load_or_extract_partition_embeddings(
        train_df,
        eval_df,
        args.partition,
        batch_size=args.batch_size,
        force_extract=args.force_extract,
    )
    print(f"Embeddings ({args.partition}) listos: train={X_train.shape}, eval={X_eval.shape}, meta={extract_meta}")

    results = fit_and_predict_context_models(X_train, train_df, X_eval, eval_df)

    out_dir = Path("results/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name, res in results.items():
        if args.partition == "val":
            expected = FROZEN_CONTEXT_SPECS[name]["expected_val_macro_f1"]
            diff = abs(res["metrics"]["macro_f1"] - expected)
            if diff > args.tol_check:
                raise AssertionError(
                    f"Desviación en {name} sobre val: obtenido {res['metrics']['macro_f1']:.6f}, "
                    f"esperado {expected:.6f} (diff={diff:.6f} > {args.tol_check})."
                )
        out_path = out_dir / f"{name}_{args.partition}.csv"
        res["predictions"].to_csv(out_path, index=False)
        summary[name] = {
            "level": res["level"],
            "macro_f1": round(res["metrics"]["macro_f1"], 6),
            "accuracy": round(res["metrics"]["accuracy"], 6),
            "predictions_csv": out_path.as_posix(),
        }

    manifest_path = Path(f"results/runs/context_inference_{args.partition}_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "partition": args.partition,
                "test_used": args.partition == "test",
                "n_train": int(len(train_df)),
                "n_eval": int(len(eval_df)),
                "extraction": extract_meta,
                "models": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Verificación completada. Manifiesto:", manifest_path)


if __name__ == "__main__":
    main()
