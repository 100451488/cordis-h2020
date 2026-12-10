"""Inferencia reproducible en validación o test para contexto congelado (L1 y L2).

Modelos congelados según DECISIONES.md y manifiestos de validación:
- context_lr_l2: DistilBERT congelado (masked mean, 768d) + l2_only + LR (C=100.0, class_weight=None) en L2.
- context_lr_l1: DistilBERT congelado (masked mean, 768d) + StandardScaler (train) + LR (C=1.0, class_weight=None) en L1.

Protocolo sin fuga:
- Los embeddings de `train` y del conjunto objetivo (`val` o `test`) se extraen con el
  encoder congelado (`eval()`, sin gradientes).
- `StandardScaler` y `LogisticRegression` se ajustan exclusivamente sobre `train`.
- En `test` exige `--confirm-frozen`, `--decision-commit` y comprobación previa en `val`,
  y nunca lee ni evalúa las etiquetas de `test`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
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

        metrics = None
        if target_col in eval_df.columns:
            y_eval = eval_df[target_col].astype(str).to_numpy()
            metrics = evaluate_predictions(y_eval, y_pred)

        if verbose:
            msg = f"[{name}] level=L{level} scaler={scaler_mode} C={spec['C']} ({elapsed:.1f}s)"
            if metrics is not None:
                msg += f" -> macro-F1={metrics['macro_f1']:.6f}, acc={metrics['accuracy']:.6f}"
            print(msg)

        pred_df = pd.DataFrame({"projectID": eval_ids, pred_col: y_pred})
        entry = {
            "level": level,
            "pred_column": pred_col,
            "predictions": pred_df,
            "fit_seconds": round(elapsed, 2),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        outputs[name] = entry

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=["val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--tol-check", type=float, default=DEFAULT_TOL)
    parser.add_argument("--confirm-frozen", action="store_true")
    parser.add_argument("--decision-commit", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.partition == "test":
        if not args.confirm_frozen or not args.decision_commit or not re.fullmatch(r"[0-9a-f]{40}", args.decision_commit):
            parser.error("--partition test requiere --confirm-frozen y SHA completo en --decision-commit.")
        subprocess.run(["git", "merge-base", "--is-ancestor", args.decision_commit, "HEAD"], check=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.force:
        existing = [
            str(args.output_dir / f"{name}_{args.partition}.csv")
            for name in FROZEN_CONTEXT_SPECS
            if (args.output_dir / f"{name}_{args.partition}.csv").exists()
        ]
        if existing:
            raise FileExistsError("Ya existen predicciones: " + ", ".join(existing) + ". Usa --force.")

    from src.load_splits import load_splits

    split_df = load_splits()
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)

    # Auditoría obligatoria en val antes de generar test
    X_train_val, X_val, val_meta = load_or_extract_partition_embeddings(
        train_df,
        val_df,
        "val",
        batch_size=args.batch_size,
        force_extract=args.force_extract,
    )
    print(f"Embeddings (val) listos: train={X_train_val.shape}, val={X_val.shape}, meta={val_meta}")
    val_results = fit_and_predict_context_models(X_train_val, train_df, X_val, val_df)

    summary = {}
    for name, res in val_results.items():
        expected = FROZEN_CONTEXT_SPECS[name]["expected_val_macro_f1"]
        observed = res["metrics"]["macro_f1"]
        diff = abs(observed - expected)
        if diff > args.tol_check:
            raise AssertionError(
                f"Desviación en {name} sobre val: obtenido {observed:.6f}, "
                f"esperado {expected:.6f} (diff={diff:.6f} > {args.tol_check})."
            )
        if args.partition == "val":
            out_path = args.output_dir / f"{name}_val.csv"
            res["predictions"].to_csv(out_path, index=False)
            summary[name] = {
                "level": res["level"],
                "macro_f1": round(observed, 6),
                "accuracy": round(res["metrics"]["accuracy"], 6),
                "predictions_csv": out_path.as_posix(),
            }

    if args.partition == "val":
        manifest_path = Path("results/runs/context_inference_val_manifest.json")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "partition": "val",
                    "test_used": False,
                    "n_train": int(len(train_df)),
                    "n_eval": int(len(val_df)),
                    "extraction": val_meta,
                    "models": summary,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("Verificación completada. Manifiesto:", manifest_path)
        return

    # Inferencia en test sin leer ni evaluar etiquetas
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    eval_cols = [c for c in test_df.columns if not c.startswith("label_")]
    X_train_test, X_test, test_meta = load_or_extract_partition_embeddings(
        train_df,
        test_df[eval_cols],
        "test",
        batch_size=args.batch_size,
        force_extract=args.force_extract,
    )
    print(f"Embeddings (test) listos: train={X_train_test.shape}, test={X_test.shape}, meta={test_meta}")
    test_results = fit_and_predict_context_models(X_train_test, train_df, X_test, test_df[eval_cols])

    for name, res in test_results.items():
        out_path = args.output_dir / f"{name}_test.csv"
        res["predictions"].to_csv(out_path, index=False)
        print(f"Guardado: {out_path} ({len(res['predictions'])} filas)")


if __name__ == "__main__":
    main()
