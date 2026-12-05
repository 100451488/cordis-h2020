"""Extensión multimodal: solo texto, solo metadatos y combinación (T11).

Protocolo:
- Usa exclusivamente `train` para ajustar imputadores, escaladores, codificadores
  categóricos, vectorizador TF-IDF y modelos de Regresión Logística.
- Metadatos permitidos: `totalCost`, `ecMaxContribution`, `startDate`, `endDate`,
  `coordinatorCountry`, `countryContr` (países únicos incluso con contribución 0)
  y `fundingScheme`. No usa títulos, convocatorias, topic ni códigos EuroSciVoc.
- Evalúa y selecciona en `val` por `macro-F1` sin consultar `test`.

Uso desde la raíz del proyecto:
    python -m src.extension
    python -m src.extension --quick
    python -m src.extension --compare
    python -m src.extension --force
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
import scipy.sparse as sp
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.bootstrap import paired_group_bootstrap
from src.evaluation import evaluate_multiclass
from src.exploration import count_unique_countries
from src.tfidf_lr import LR_MAX_ITER, LR_TOL, N_THREADS, SEED, evaluate, joined, make_classifier, make_vectorizer

METADATA_COLUMNS = [
    "totalCost",
    "ecMaxContribution",
    "startDate",
    "endDate",
    "coordinatorCountry",
    "countryContr",
    "fundingScheme",
]

NUMERIC_FEATURES = [
    "log1p_total_cost",
    "log1p_ec_contribution",
    "ec_to_cost_ratio",
    "duration_days",
    "start_year",
    "n_countries",
]

CATEGORICAL_FEATURES = ["coordinatorCountry", "fundingScheme"]

GRID = {
    "class_weight": [None, "balanced"],
    "C": [0.1, 1.0, 10.0, 100.0],
}

QUICK_GRID = {
    "class_weight": [None, "balanced"],
    "C": [1.0],
}

TABLE_SEARCH = Path("results/tables/extension_validation_search.csv")
TABLE_COMPARISON = Path("results/tables/extension_modality_comparison_val.csv")
RUN_LOG = Path("results/runs/extension_run.json")
PRED_TEXT = Path("results/predictions/extension_text_val.csv")
PRED_META = Path("results/predictions/extension_metadata_val.csv")
PRED_COMBINED = Path("results/predictions/extension_combined_val.csv")


def build_metadata_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Construye variables derivadas limpias a partir de los metadatos del proyecto."""
    missing = [col for col in METADATA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas de metadatos: {missing}")

    cost = pd.to_numeric(df["totalCost"], errors="coerce").to_numpy(dtype=np.float64)
    ec = pd.to_numeric(df["ecMaxContribution"], errors="coerce").to_numpy(dtype=np.float64)

    # Negativos se marcan como NaN antes de log1p para imputarse con la mediana de train.
    cost_nonneg = np.where(np.isfinite(cost) & (cost >= 0.0), cost, np.nan)
    ec_nonneg = np.where(np.isfinite(ec) & (ec >= 0.0), ec, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cost_nonneg > 0.0, ec_nonneg / cost_nonneg, np.nan)
    ratio = np.clip(ratio, 0.0, 2.0)

    start = pd.to_datetime(df["startDate"], errors="coerce")
    end = pd.to_datetime(df["endDate"], errors="coerce")
    duration_days = (end - start).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    duration_days = np.where(duration_days >= 0.0, duration_days, np.nan)

    start_year = start.dt.year.to_numpy(dtype=np.float64)
    n_countries = df["countryContr"].apply(count_unique_countries).to_numpy(dtype=np.float64)

    out = pd.DataFrame(
        {
            "log1p_total_cost": np.log1p(cost_nonneg),
            "log1p_ec_contribution": np.log1p(ec_nonneg),
            "ec_to_cost_ratio": ratio,
            "duration_days": duration_days,
            "start_year": start_year,
            "n_countries": n_countries,
        },
        index=df.index,
    )

    for col in CATEGORICAL_FEATURES:
        cleaned = df[col].fillna("__MISSING__").astype(str).str.strip()
        cleaned = cleaned.replace("", "__MISSING__")
        out[col] = cleaned

    return out


def make_metadata_preprocessor() -> ColumnTransformer:
    """Crea el preprocesador de metadatos (imputación + escalado + one-hot)."""
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", dtype=np.float32)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.3,
    )


def search_modality(
    modality_name: str,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    grid: dict,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Evalúa la rejilla de LR para una modalidad y devuelve filas + mejor resultado."""
    rows = []
    best = None
    combos = list(itertools.product(grid["class_weight"], grid["C"]))

    for idx, (class_weight, c_val) in enumerate(combos, start=1):
        t0 = time.perf_counter()
        with threadpool_limits(limits=N_THREADS):
            clf = make_classifier(c_val, class_weight)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)
        elapsed = time.perf_counter() - t0
        metrics = evaluate(y_val, y_pred)

        row = {
            "modality": modality_name,
            "n_features": int(X_train.shape[1]),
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
                f"[{modality_name} {idx}/{len(combos)}] weight={class_weight} C={c_val} -> "
                f"macro-F1={metrics['macro_f1']:.4f}, acc={metrics['accuracy']:.4f} ({elapsed:.1f}s)"
            )

        if best is None or row["macro_f1"] > best["row"]["macro_f1"]:
            best = {"row": row, "y_pred": y_pred}

    return rows, best


def compare_saved(split_df):
    """Verifica las predicciones de la búsqueda y compara las modalidades en val."""
    val = split_df.loc[split_df["split"].eq("val")].copy()
    val.index = val["projectID"].astype(str)
    truth = val["label_code_l2"].astype(str)
    labels = sorted(split_df.loc[split_df["split"].eq("train"), "label_code_l2"].astype(str).unique())
    table = pd.read_csv(TABLE_COMPARISON).set_index("modality")
    paths = {"text_only": PRED_TEXT, "metadata_only": PRED_META, "text_plus_metadata": PRED_COMBINED}
    if not table.index.is_unique or set(table.index) != set(paths):
        raise ValueError("Revisa las modalidades en la tabla de comparación.")
    predictions = {}
    for name, path in paths.items():
        frame = pd.read_csv(path, dtype="string").set_index("projectID")
        pred = frame["pred_label_code_l2"]
        metrics, _, _ = evaluate_multiclass(truth, pred, labels)
        for key in ("accuracy", "macro_f1"):
            if not np.isclose(metrics[key], table.loc[name, key], atol=1e-10, rtol=0):
                raise ValueError(f"{name}: {key} difiere entre la tabla y las predicciones.")
        print(f"{name}: macro-F1={metrics['macro_f1']:.6f}, accuracy={metrics['accuracy']:.6f}")
        predictions[name] = pred
    result = paired_group_bootstrap(
        truth, predictions["text_plus_metadata"], predictions["text_only"],
        val["summary_group"], labels, repetitions=2000, seed=SEED,
    )
    print(f"Validación, combinación menos texto: Δmacro-F1={result['observed_delta']:+.6f}, "
          f"IC 95 % por grupos [{result['ci95_low']:+.6f}, {result['ci95_high']:+.6f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare", action="store_true", help="Verifica resultados existentes sin entrenar.")
    modes.add_argument("--quick", action="store_true", help="Prueba corta con 2 configs por modalidad.")
    parser.add_argument("--force", action="store_true", help="Sobrescribe resultados existentes.")
    args = parser.parse_args()

    outputs = [TABLE_SEARCH, TABLE_COMPARISON, RUN_LOG, PRED_TEXT, PRED_META, PRED_COMBINED]
    if not args.compare and not args.quick and not args.force:
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise FileExistsError(
                "Ya existen resultados de extensión: " + ", ".join(existing) + ". Usa --force para sobrescribir."
            )

    from src.load_splits import load_splits
    from src.preprocessing import build_or_load_tokens

    split_df = load_splits()
    if args.compare:
        compare_saved(split_df)
        return
    split_df = split_df.loc[split_df["split"].isin(["train", "val"])].copy()
    tokens, token_signature = build_or_load_tokens(
        split_df["projectID"].astype(str), split_df["summary"]
    )

    train_df = split_df[split_df["split"] == "train"].copy()
    val_df = split_df[split_df["split"] == "val"].copy()
    if args.quick:
        train_df = train_df.head(600).copy()
        val_df = val_df.head(200).copy()

    y_train = train_df["label_code_l2"].astype(str).to_numpy()
    y_val = val_df["label_code_l2"].astype(str).to_numpy()

    # 1. Texto (TF-IDF unigramas y bigramas ajustado solo en train)
    train_docs = joined(tokens[str(pid)] for pid in train_df["projectID"])
    val_docs = joined(tokens[str(pid)] for pid in val_df["projectID"])
    vectorizer = make_vectorizer((1, 2))
    X_tr_text = vectorizer.fit_transform(train_docs)
    X_va_text = vectorizer.transform(val_docs)

    # 2. Metadatos (imputación, escalado y one-hot ajustados solo en train)
    meta_tr_raw = build_metadata_frame(train_df)
    meta_va_raw = build_metadata_frame(val_df)
    meta_prep = make_metadata_preprocessor()
    X_tr_meta = sp.csr_matrix(meta_prep.fit_transform(meta_tr_raw), dtype=np.float32)
    X_va_meta = sp.csr_matrix(meta_prep.transform(meta_va_raw), dtype=np.float32)

    # 3. Combinación texto + metadatos
    X_tr_comb = sp.hstack([X_tr_text, X_tr_meta], format="csr", dtype=np.float32)
    X_va_comb = sp.hstack([X_va_text, X_va_meta], format="csr", dtype=np.float32)

    grid = QUICK_GRID if args.quick else GRID

    all_rows = []
    best_by_modality = {}
    for mod_name, X_tr, X_va in [
        ("text_only", X_tr_text, X_va_text),
        ("metadata_only", X_tr_meta, X_va_meta),
        ("text_plus_metadata", X_tr_comb, X_va_comb),
    ]:
        rows, best = search_modality(mod_name, X_tr, y_train, X_va, y_val, grid)
        all_rows.extend(rows)
        best_by_modality[mod_name] = best

    comparison_df = pd.DataFrame(
        [best_by_modality[m]["row"] for m in ["text_only", "metadata_only", "text_plus_metadata"]]
    )
    print("\nCOMPARATIVA EN VALIDACIÓN (mejor configuración por modalidad)")
    print(comparison_df.to_string(index=False))

    if args.quick:
        print("\nPrueba corta: no se guardan resultados definitivos.")
        return

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(all_rows).to_csv(TABLE_SEARCH, index=False)
    comparison_df.to_csv(TABLE_COMPARISON, index=False)

    val_ids = val_df["projectID"].astype(str).to_numpy()
    for mod_name, pred_path in [
        ("text_only", PRED_TEXT),
        ("metadata_only", PRED_META),
        ("text_plus_metadata", PRED_COMBINED),
    ]:
        pd.DataFrame(
            {
                "projectID": val_ids,
                "pred_label_code_l2": best_by_modality[mod_name]["y_pred"],
            }
        ).to_csv(pred_path, index=False)

    RUN_LOG.write_text(
        json.dumps(
            {
                "task": "T11 Extensión: texto, metadatos y combinación",
                "selection": "max macro-F1 en validación",
                "test_used": False,
                "seed": SEED,
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "metadata_columns": METADATA_COLUMNS,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "logistic_regression": {
                    "tol": LR_TOL,
                    "max_iter": LR_MAX_ITER,
                    "threads": N_THREADS,
                },
                "grid": {k: [str(v) for v in vals] for k, vals in GRID.items()},
                "best_by_modality": {m: best_by_modality[m]["row"] for m in best_by_modality},
                "preprocessing": token_signature,
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scipy": scipy.__version__,
                    "scikit_learn": sklearn.__version__,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nGuardado: {TABLE_SEARCH}, {TABLE_COMPARISON}, {RUN_LOG}")


if __name__ == "__main__":
    main()
