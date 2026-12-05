"""TF-IDF + regresión logística (T06).

Protocolo:
- Los tokens proceden de src/preprocessing.py (transformación por
  documento, sin parámetros ajustados con el corpus).
- TfidfVectorizer (vocabulario, min_df, max_df e IDF) se ajusta SOLO con
  train y se aplica después a validación.
- Cada configuración se entrena con train y se evalúa en validación.
  La mejor se elige por macro-F1 de validación.
- No se lee ni se evalúa la partición de test.
- Reproducibilidad numérica: un solo hilo de cálculo y criterio de
  convergencia estricto (tol=1e-6). Con la tolerancia por defecto, las
  configuraciones poco regularizadas (C alto) se detenían en puntos
  distintos según el ordenador y el número de hilos.

Uso, desde la raíz del proyecto:

    python -m src.tfidf_lr            # búsqueda completa (12 configuraciones)
    python -m src.tfidf_lr --level 1  # control directo de las raíces L1
    python -m src.tfidf_lr --quick    # prueba corta con 2 configuraciones
    python -m src.tfidf_lr --force    # permite sobrescribir resultados
"""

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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

SEED = 42

# Protocolo de referencia acordado tras la revisión de reproducibilidad.
LR_TOL = 1e-6
LR_MAX_ITER = 5000
N_THREADS = 1

# Parámetros fijos del vectorizador, tomados del Apéndice A del enunciado.
TFIDF_FIXED = {
    "min_df": 5,
    "max_df": 0.5,
    "sublinear_tf": True,
}

# Rejilla: 2 n-gramas x 2 pesos de clase x 3 valores de C = 12.
GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "class_weight": [None, "balanced"],
    "C": [1.0, 10.0, 100.0],
}

QUICK_GRID = {
    "ngram_range": [(1, 1)],
    "class_weight": [None, "balanced"],
    "C": [10.0],
}

TABLE_SEARCH = Path("results/tables/tfidf_lr_validation_search.csv")
TABLE_PER_CLASS = Path("results/tables/tfidf_lr_best_per_class_val.csv")
RUN_LOG = Path("results/runs/tfidf_lr_run.json")
PRED_VAL = Path("results/predictions/tfidf_lr_val.csv")


def joined(token_lists):
    """Une los tokens con espacios para que TfidfVectorizer forme n-gramas."""
    return [" ".join(tokens) for tokens in token_lists]


def make_vectorizer(ngram_range):
    """Vectorizador sobre texto ya tokenizado y en minúsculas."""
    return TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        preprocessor=None,
        lowercase=False,
        ngram_range=ngram_range,
        dtype=np.float32,
        **TFIDF_FIXED,
    )


def make_classifier(C, class_weight):
    return LogisticRegression(
        C=C,
        class_weight=class_weight,
        tol=LR_TOL,
        max_iter=LR_MAX_ITER,
        random_state=SEED,
    )


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def run_search(train_docs, y_train, val_docs, y_val, grid, verbose=True):
    """Ajusta cada configuración en train y la evalúa en validación.

    Devuelve la tabla de resultados y las predicciones de validación de la
    mejor configuración por macro-F1.
    """
    rows = []
    best = None
    vectorized = {}

    for ngram_range in grid["ngram_range"]:
        start = time.perf_counter()
        vectorizer = make_vectorizer(ngram_range)
        X_train = vectorizer.fit_transform(train_docs)   # solo train
        X_val = vectorizer.transform(val_docs)
        vectorized[ngram_range] = (
            X_train, X_val, len(vectorizer.vocabulary_),
            time.perf_counter() - start,
        )
        if verbose:
            print(f"TF-IDF {ngram_range}: vocabulario "
                  f"{len(vectorizer.vocabulary_)} términos, "
                  f"{X_train.nnz / X_train.shape[0]:.0f} no nulos por documento")

    configs = list(itertools.product(
        grid["ngram_range"], grid["class_weight"], grid["C"]
    ))

    for number, (ngram_range, class_weight, C) in enumerate(configs, start=1):
        X_train, X_val, vocab_size, vec_seconds = vectorized[ngram_range]

        start = time.perf_counter()
        model = make_classifier(C, class_weight)
        with threadpool_limits(limits=N_THREADS):
            model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        y_pred = model.predict(X_val)
        metrics = evaluate(y_val, y_pred)

        row = {
            "config": number,
            "ngram_range": f"{ngram_range[0]}-{ngram_range[1]}",
            "class_weight": class_weight or "none",
            "C": C,
            "vocab_size": vocab_size,
            **{f"val_{name}": round(value, 4) for name, value in metrics.items()},
            "n_iter": int(np.max(model.n_iter_)),
            "fit_seconds": round(fit_seconds, 1),
        }
        rows.append(row)

        if verbose:
            print(f"[{number:2d}/{len(configs)}] ngram={row['ngram_range']} "
                  f"cw={row['class_weight']:8s} C={C:<6g} "
                  f"macro-F1={metrics['macro_f1']:.4f} "
                  f"acc={metrics['accuracy']:.4f} ({fit_seconds:.0f} s)")

        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": metrics["macro_f1"], "row": row,
                    "y_pred": y_pred, "classes": model.classes_}

    return pd.DataFrame(rows), best


def per_class_table(y_val, y_pred, labels, names, level=2):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_val, y_pred, labels=labels, zero_division=0
    )
    table = pd.DataFrame({
        f"label_code_l{level}": labels,
        f"label_name_l{level}": [names.get(label, "") for label in labels],
        "support_val": support,
        "precision": precision.round(4),
        "recall": recall.round(4),
        "f1": f1.round(4),
    })
    return table.sort_values("support_val", ascending=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Prueba corta con 2 configuraciones.")
    parser.add_argument("--force", action="store_true",
                        help="Sobrescribe resultados existentes.")
    parser.add_argument("--level", type=int, choices=(1, 2), default=2,
                        help="Nivel de la etiqueta objetivo (por defecto, 2).")
    args = parser.parse_args()
    code_column = f"label_code_l{args.level}"
    name_column = f"label_name_l{args.level}"

    table_search, table_per_class, run_log, pred_val = TABLE_SEARCH, TABLE_PER_CLASS, RUN_LOG, PRED_VAL
    if args.level == 1:
        table_search = Path("results/tables/tfidf_lr_l1_validation_search.csv")
        table_per_class = Path("results/tables/tfidf_lr_l1_best_per_class_val.csv")
        run_log = Path("results/runs/tfidf_lr_l1_run.json")
        pred_val = Path("results/predictions/tfidf_lr_l1_val.csv")
    outputs = [table_search, table_per_class, run_log, pred_val]
    if not args.quick and not args.force:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(
                "Ya existen resultados: " + ", ".join(existing)
                + ". Revísalos o usa --force."
            )

    from src.load_splits import load_splits
    from src.preprocessing import build_or_load_tokens

    split_df = load_splits()
    split_df = split_df.loc[split_df["split"].isin(["train", "val"])]
    tokens, token_signature = build_or_load_tokens(
        split_df["projectID"].astype(str), split_df["summary"]
    )

    train = split_df[split_df["split"] == "train"]
    val = split_df[split_df["split"] == "val"]
    # Test no se utiliza en este script.

    from src.model_provenance import build_provenance

    provenance = build_provenance(split_df, tokens, level=args.level)
    train_docs = joined(tokens[str(pid)] for pid in train["projectID"])
    val_docs = joined(tokens[str(pid)] for pid in val["projectID"])
    y_train = train[code_column].astype(str).to_numpy()
    y_val = val[code_column].astype(str).to_numpy()

    empty_train = sum(not doc for doc in train_docs)
    empty_val = sum(not doc for doc in val_docs)
    print(f"Train: {len(train_docs)} proyectos ({empty_train} sin tokens). "
          f"Validación: {len(val_docs)} ({empty_val} sin tokens).")

    grid = QUICK_GRID if args.quick else GRID
    results, best = run_search(train_docs, y_train, val_docs, y_val, grid)

    print("\nMEJOR CONFIGURACIÓN (macro-F1 de validación)")
    print(pd.Series(best["row"]).to_string())

    if args.quick:
        print("\nPrueba corta: no se guardan resultados.")
        return

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(table_search, index=False)

    unique_labels = split_df.drop_duplicates(code_column)
    names = dict(zip(unique_labels[code_column].astype(str),
                     unique_labels[name_column]))
    labels = sorted(set(y_train), key=lambda code: (len(code), code))
    per_class_table(y_val, best["y_pred"], labels, names, args.level).to_csv(
        table_per_class, index=False
    )

    pd.DataFrame({
        "projectID": val["projectID"].astype(str).to_numpy(),
        f"pred_{code_column}": best["y_pred"],
    }).to_csv(pred_val, index=False)

    run_log.write_text(json.dumps({
        "task": "T06 TF-IDF + LR" if args.level == 2 else "Control directo L1 TF-IDF + LR",
        "label_level": args.level,
        "selection": "max macro-F1 en validación",
        "test_used": False,
        "seed": SEED,
        "n_train": len(train_docs),
        "n_val": len(val_docs),
        "tfidf_fixed": TFIDF_FIXED,
        "logistic_regression": {"tol": LR_TOL, "max_iter": LR_MAX_ITER,
                                "threads": N_THREADS},
        "grid": {key: [str(value) for value in values]
                 for key, values in GRID.items()},
        "best": best["row"],
        "preprocessing": token_signature,
        "provenance": provenance,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nGuardado: {table_search}, {table_per_class}, {run_log}")
    print(f"Predicciones de validación (fuera de Git): {pred_val}")
    print("No se ha utilizado la partición de test.")


if __name__ == "__main__":
    main()
