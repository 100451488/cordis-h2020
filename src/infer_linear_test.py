"""Inferencia reproducible en validación o test para los 4 modelos lineales fijados.

Modelos congelados según DECISIONES.md (8 de diciembre de 2026):
1. tfidf_lr_l1          : TF-IDF (1,2) + LR (C=10.0, class_weight="balanced") en L1 (6 raíces).
2. extension_text_l2    : TF-IDF (1,2) + LR (C=10.0, class_weight="balanced") en L2 (39 clases).
3. extension_metadata_l2: Metadatos + LR (C=100.0, class_weight=None) en L2 (39 clases).
4. extension_combined_l2: TF-IDF (1,2) + Metadatos + LR (C=10.0, class_weight="balanced") en L2.

Protocolo sin fuga:
- Todos los vectorizadores, imputadores, escaladores, codificadores one-hot y
  clasificadores se ajustan exclusivamente sobre `train`.
- Por defecto evalúa únicamente sobre `val` para verificar que se reproducen
  las cifras congeladas en DECISIONES.md. Solo accede a `test` si se indica
  explícitamente `--partition test`.

Uso desde la raíz del proyecto:
    python -m src.infer_linear_test --partition val
    python -m src.infer_linear_test --partition test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from src.extension import build_metadata_frame, make_metadata_preprocessor
from src.tfidf_lr import N_THREADS, SEED, evaluate, joined, make_classifier, make_vectorizer

FROZEN_LINEAR_SPECS = {
    "tfidf_lr_l1": {
        "level": 1,
        "modality": "text_only",
        "C": 10.0,
        "class_weight": "balanced",
        "expected_val_macro_f1": 0.633344,
    },
    "extension_text_l2": {
        "level": 2,
        "modality": "text_only",
        "C": 10.0,
        "class_weight": "balanced",
        "expected_val_macro_f1": 0.398568,
    },
    "extension_metadata_l2": {
        "level": 2,
        "modality": "metadata_only",
        "C": 100.0,
        "class_weight": None,
        "expected_val_macro_f1": 0.063467,
    },
    "extension_combined_l2": {
        "level": 2,
        "modality": "text_plus_metadata",
        "C": 10.0,
        "class_weight": "balanced",
        "expected_val_macro_f1": 0.389289,
    },
}

TEST_TOKENS_CACHE = Path("artifacts/tokens/summary_tokens_test_spacy.json")


def load_or_tokenize_test_split(
    test_df: pd.DataFrame, *, n_process: int = 1, verbose: bool = True
) -> dict[str, list[str]]:
    """Tokeniza los resúmenes de test sin sobrescribir la caché oficial de train+val."""
    import spacy
    from src.preprocessing import MIN_TOKEN_LENGTH, SPACY_MODEL, _ids_fingerprint, load_nlp, tokenize_texts

    test_ids = test_df["projectID"].astype(str).tolist()
    test_summaries = test_df["summary"].fillna("").astype(str).tolist()

    nlp = load_nlp()
    signature = {
        "input_sha256": _ids_fingerprint(test_ids, test_summaries),
        "spacy_version": spacy.__version__,
        "model": SPACY_MODEL,
        "model_version": nlp.meta.get("version"),
        "min_token_length": MIN_TOKEN_LENGTH,
        "rules": "lemma_lower, is_alpha, not is_stop, len>=3",
    }

    if TEST_TOKENS_CACHE.is_file():
        cached = json.loads(TEST_TOKENS_CACHE.read_text(encoding="utf-8"))
        if cached.get("signature") == signature:
            if verbose:
                print(f"Tokens de test leídos de la caché: {TEST_TOKENS_CACHE}")
            return cached["tokens"]

    if verbose:
        print(f"Lematizando {len(test_summaries)} resúmenes de test con spaCy...")
    t0 = time.perf_counter()
    token_lists = tokenize_texts(test_summaries, nlp=nlp, n_process=n_process)
    elapsed = time.perf_counter() - t0
    tokens = dict(zip(test_ids, token_lists))

    TEST_TOKENS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    TEST_TOKENS_CACHE.write_text(
        json.dumps({"signature": signature, "seconds": round(elapsed, 1), "tokens": tokens}),
        encoding="utf-8",
    )
    if verbose:
        print(f"Tokens de test guardados en {TEST_TOKENS_CACHE} ({elapsed:.1f} s).")
    return tokens


def fit_and_predict_linear_models(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    tokens_by_id: dict[str, list[str]],
    *,
    models: list[str] | None = None,
    min_df: int | None = None,
    max_df: float | None = None,
    verbose: bool = True,
) -> dict[str, dict]:
    """Ajusta los modelos lineales fijados solo con `train_df` y predice sobre `eval_df`."""
    selected = list(FROZEN_LINEAR_SPECS) if models is None else list(models)
    unknown = [m for m in selected if m not in FROZEN_LINEAR_SPECS]
    if unknown:
        raise ValueError(f"Modelos desconocidos: {unknown}")

    train_ids = train_df["projectID"].astype(str).tolist()
    eval_ids = eval_df["projectID"].astype(str).tolist()

    needs_text = any(FROZEN_LINEAR_SPECS[m]["modality"] in ("text_only", "text_plus_metadata") for m in selected)
    needs_meta = any(FROZEN_LINEAR_SPECS[m]["modality"] in ("metadata_only", "text_plus_metadata") for m in selected)

    X_tr_text = X_ev_text = None
    if needs_text:
        train_docs = joined(tokens_by_id[pid] for pid in train_ids)
        eval_docs = joined(tokens_by_id[pid] for pid in eval_ids)
        vectorizer = make_vectorizer((1, 2))
        if min_df is not None:
            vectorizer.set_params(min_df=min_df)
        if max_df is not None:
            vectorizer.set_params(max_df=max_df)
        X_tr_text = vectorizer.fit_transform(train_docs)
        X_ev_text = vectorizer.transform(eval_docs)

    X_tr_meta = X_ev_meta = None
    if needs_meta:
        meta_tr_raw = build_metadata_frame(train_df)
        meta_ev_raw = build_metadata_frame(eval_df)
        meta_prep = make_metadata_preprocessor()
        X_tr_meta = sp.csr_matrix(meta_prep.fit_transform(meta_tr_raw), dtype=np.float32)
        X_ev_meta = sp.csr_matrix(meta_prep.transform(meta_ev_raw), dtype=np.float32)

    X_tr_comb = X_ev_comb = None
    if needs_text and needs_meta:
        X_tr_comb = sp.hstack([X_tr_text, X_tr_meta], format="csr", dtype=np.float32)
        X_ev_comb = sp.hstack([X_ev_text, X_ev_meta], format="csr", dtype=np.float32)

    matrices = {
        "text_only": (X_tr_text, X_ev_text),
        "metadata_only": (X_tr_meta, X_ev_meta),
        "text_plus_metadata": (X_tr_comb, X_ev_comb),
    }

    results: dict[str, dict] = {}
    for model_key in selected:
        spec = FROZEN_LINEAR_SPECS[model_key]
        level = spec["level"]
        label_col = f"label_code_l{level}"
        pred_col = f"pred_label_code_l{level}"
        X_tr, X_ev = matrices[spec["modality"]]
        y_train = train_df[label_col].astype(str).to_numpy()

        t0 = time.perf_counter()
        with threadpool_limits(limits=N_THREADS):
            clf = make_classifier(spec["C"], spec["class_weight"])
            clf.fit(X_tr, y_train)
            y_pred = clf.predict(X_ev)
        elapsed = round(time.perf_counter() - t0, 2)

        pred_df = pd.DataFrame({"projectID": eval_ids, pred_col: np.asarray(y_pred, dtype=str)})
        info = {
            "model_key": model_key,
            "level": level,
            "prediction_column": pred_col,
            "n_features": int(X_tr.shape[1]),
            "C": spec["C"],
            "class_weight": spec["class_weight"],
            "n_iter": int(np.max(clf.n_iter_)),
            "fit_seconds": elapsed,
            "predictions": pred_df,
        }

        if label_col in eval_df.columns:
            y_eval = eval_df[label_col].astype(str).to_numpy()
            info["metrics"] = evaluate(y_eval, y_pred)

        if verbose:
            msg = (
                f"[{model_key}] L{level} | features={info['n_features']} | "
                f"C={spec['C']} weight={spec['class_weight']} | {elapsed:.2f}s"
            )
            if "metrics" in info:
                msg += (
                    f" | macro-F1={info['metrics']['macro_f1']:.6f} "
                    f"| acc={info['metrics']['accuracy']:.6f}"
                )
            print(msg)

        results[model_key] = info

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition",
        choices=("val", "test"),
        default="val",
        help="Partición objetivo (por defecto `val` por seguridad; usar `test` solo tras cerrar la selección).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directorio donde guardar los CSV de predicciones (fuera de Git).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(FROZEN_LINEAR_SPECS),
        default=list(FROZEN_LINEAR_SPECS),
        help="Subconjunto de modelos lineales a ejecutar.",
    )
    parser.add_argument(
        "--skip-val-check",
        action="store_true",
        help="Omite la comprobación previa de reproducción en `val` cuando se ejecuta sobre `test`.",
    )
    parser.add_argument(
        "--val-tolerance",
        type=float,
        default=1e-3,
        help="Tolerancia máxima aceptada en macro-F1 de `val` frente a DECISIONES.md.",
    )
    parser.add_argument("--force", action="store_true", help="Sobrescribe CSV de predicciones existentes.")
    args = parser.parse_args()

    from src.load_splits import load_splits
    from src.preprocessing import build_or_load_tokens

    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_paths = {m: args.output_dir / f"{m}_{args.partition}.csv" for m in args.models}
    if not args.force:
        existing = [str(p) for p in target_paths.values() if p.exists()]
        if existing:
            raise FileExistsError(
                "Ya existen predicciones: " + ", ".join(existing) + ". Usa --force para sobrescribir."
            )

    split_df = load_splits()
    train_val_df = split_df.loc[split_df["split"].isin(["train", "val"])].copy()
    tokens, _ = build_or_load_tokens(
        train_val_df["projectID"].astype(str), train_val_df["summary"]
    )

    train_df = split_df.loc[split_df["split"].eq("train")].reset_index(drop=True)
    val_df = split_df.loc[split_df["split"].eq("val")].reset_index(drop=True)

    if args.partition == "val" or not args.skip_val_check:
        print("=== Verificación de los modelos lineales congelados en validación (4.799 proyectos) ===")
        val_results = fit_and_predict_linear_models(
            train_df, val_df, tokens, models=args.models, verbose=True
        )
        for model_key, res in val_results.items():
            expected = FROZEN_LINEAR_SPECS[model_key]["expected_val_macro_f1"]
            observed = res["metrics"]["macro_f1"]
            diff = abs(observed - expected)
            if diff > args.val_tolerance:
                raise RuntimeError(
                    f"[{model_key}] Discrepancia en validación: observado={observed:.6f}, "
                    f"esperado={expected:.6f} (diff={diff:.6f} > {args.val_tolerance})."
                )
            print(f"  [OK val] {model_key}: observado={observed:.6f} vs congelado={expected:.6f}")

        if args.partition == "val":
            for model_key, res in val_results.items():
                out_path = target_paths[model_key]
                res["predictions"].to_csv(out_path, index=False)
                print(f"  Guardado: {out_path}")
            return

    print("\n=== Inferencia final de modelos lineales sobre TEST (4.795 proyectos) ===")
    test_df = split_df.loc[split_df["split"].eq("test")].reset_index(drop=True)
    test_tokens = load_or_tokenize_test_split(test_df, verbose=True)
    all_tokens = {**tokens, **test_tokens}

    eval_cols = [c for c in test_df.columns if not c.startswith("label_")]
    test_results = fit_and_predict_linear_models(
        train_df, test_df[eval_cols], all_tokens, models=args.models, verbose=True
    )
    for model_key, res in test_results.items():
        out_path = target_paths[model_key]
        res["predictions"].to_csv(out_path, index=False)
        print(f"  Guardado: {out_path} ({len(res['predictions'])} filas)")


if __name__ == "__main__":
    main()