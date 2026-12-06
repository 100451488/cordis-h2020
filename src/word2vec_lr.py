"""Word2Vec (media de embeddings) + regresión logística (T07).

Decisiones:
- Embeddings entrenados con este corpus, SOLO con los resúmenes de train,
  a partir de los mismos tokens de src/preprocessing.py que TF-IDF.
- Vector del documento: media de los vectores de sus tokens que están en
  el vocabulario de Word2Vec. Los tokens fuera de vocabulario (OOV) se
  omiten. Un documento sin ningún token en el vocabulario recibe el
  vector cero; se cuentan y se conservan (no se elimina ningún proyecto).
- Hay OOV incluso entrenando con el corpus: palabras con menos de
  min_count apariciones en train y palabras que solo aparecen en
  validación o test.
- StandardScaler se ajusta SOLO con train, dentro de un Pipeline.
- Cada configuración se entrena con train y se evalúa en validación.
  La mejor se elige por macro-F1 de validación. No se usa test.
- Reproducibilidad: un solo hilo (con varios hilos el resultado depende
  del reparto de trabajo), semilla fija y una función hash explícita y
  estable para inicializar los vectores. La regresión logística reutiliza
  el protocolo numérico de TF-IDF (un hilo, tolerancia y máximo de iteraciones).

Uso, desde la raíz del proyecto:

    python -m src.word2vec_lr            # búsqueda completa (6 configuraciones)
    python -m src.word2vec_lr --quick    # prueba corta
    python -m src.word2vec_lr --force    # permite sobrescribir resultados
"""

import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.tfidf_lr import (
    LR_MAX_ITER, LR_TOL, N_THREADS, evaluate, make_classifier, per_class_table,
)
from src.evaluation import evaluate_multiclass
from src.model_provenance import build_provenance
from src.word2vec_hash import stable_hash

SEED = 42

W2V_PARAMS = {
    "vector_size": 200,
    "window": 5,
    "min_count": 5,
    "sg": 1,          # skip-gram
    "epochs": 10,
}

# Rejilla de la regresión logística: 2 pesos de clase x 3 valores de C = 6.
GRID = {
    "class_weight": [None, "balanced"],
    "C": [0.01, 0.1, 1.0],
}

QUICK_GRID = {
    "class_weight": ["balanced"],
    "C": [0.1],
}

# La v1 podía guardar una referencia a __main__.stable_hash.
MODEL_DIR = Path("artifacts/word2vec/v2")
MODEL_PATH = MODEL_DIR / "w2v_train.model"
MODEL_INFO = MODEL_DIR / "w2v_train.json"
TABLE_SEARCH = Path("results/tables/w2v_lr_validation_search.csv")
TABLE_PER_CLASS = Path("results/tables/w2v_lr_best_per_class_val.csv")
TABLE_OOV = Path("results/tables/w2v_oov_by_split.csv")
RUN_LOG = Path("results/runs/w2v_lr_run.json")
PRED_VAL = Path("results/predictions/w2v_lr_val.csv")


def train_word2vec(token_lists, params=None, seed=SEED):
    """Entrena Word2Vec con las listas de tokens recibidas (solo train)."""
    from gensim.models import Word2Vec

    params = {**W2V_PARAMS, **(params or {})}
    return Word2Vec(
        sentences=list(token_lists),
        seed=seed,
        workers=1,
        hashfxn=stable_hash,
        **params,
    )


def doc_vectors(token_lists, keyed_vectors):
    """Media de los embeddings de cada documento y estadísticas de OOV.

    Devuelve la matriz (n_docs, dim) y un diccionario con el número total
    de tokens, los tokens OOV y los documentos sin ningún token útil.
    """
    dim = keyed_vectors.vector_size
    rows = []
    total_tokens = oov_tokens = empty_docs = 0

    for tokens in token_lists:
        known = [token for token in tokens if token in keyed_vectors]
        total_tokens += len(tokens)
        oov_tokens += len(tokens) - len(known)
        if known:
            rows.append(np.mean(keyed_vectors[known], axis=0))
        else:
            empty_docs += 1
            rows.append(np.zeros(dim, dtype=np.float32))

    matrix = np.vstack(rows) if rows else np.zeros((0, dim), dtype=np.float32)
    stats = {
        "documents": len(rows),
        "tokens": total_tokens,
        "oov_tokens": oov_tokens,
        "oov_rate": oov_tokens / total_tokens if total_tokens else 0.0,
        "docs_without_known_tokens": empty_docs,
    }
    return matrix, stats


def make_model(C, class_weight):
    return make_pipeline(
        StandardScaler(),
        make_classifier(C, class_weight),
    )


def run_search(X_train, y_train, X_val, y_val, grid, verbose=True):
    rows = []
    best = None
    configs = list(itertools.product(grid["class_weight"], grid["C"]))

    for number, (class_weight, C) in enumerate(configs, start=1):
        start = time.perf_counter()
        model = make_model(C, class_weight)
        with threadpool_limits(limits=N_THREADS):
            model.fit(X_train, y_train)       # scaler y LR solo con train
            fit_seconds = time.perf_counter() - start
            y_pred = model.predict(X_val)
        metrics = evaluate(y_val, y_pred)
        row = {
            "config": number,
            "class_weight": class_weight or "none",
            "C": C,
            **{f"val_{name}": round(value, 4) for name, value in metrics.items()},
            "n_iter": int(np.max(model[-1].n_iter_)),
            "fit_seconds": round(fit_seconds, 1),
        }
        rows.append(row)

        if verbose:
            print(f"[{number}/{len(configs)}] cw={row['class_weight']:8s} "
                  f"C={C:<5g} macro-F1={metrics['macro_f1']:.4f} "
                  f"acc={metrics['accuracy']:.4f} ({fit_seconds:.0f} s)")

        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": metrics["macro_f1"], "row": row,
                    "y_pred": y_pred}

    return pd.DataFrame(rows), best


def load_or_train(train_tokens, token_signature, verbose=True):
    """Reutiliza el modelo guardado si corresponde a los mismos datos."""
    import gensim
    from gensim.models import Word2Vec

    info = {
        "params": W2V_PARAMS,
        "seed": SEED,
        "workers": 1,
        "gensim_version": gensim.__version__,
        "tokens_signature": token_signature,
        "n_train_docs": len(train_tokens),
        "train_tokens_sha256": hashlib.sha256(
            json.dumps(train_tokens, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }

    if MODEL_PATH.is_file() and MODEL_INFO.is_file():
        saved = json.loads(MODEL_INFO.read_text(encoding="utf-8"))
        if saved.get("info") == info:
            if verbose:
                print(f"Word2Vec leído de {MODEL_PATH}")
            return Word2Vec.load(str(MODEL_PATH)), info, saved.get("seconds")

    if verbose:
        print(f"Entrenando Word2Vec con {len(train_tokens)} resúmenes de "
              "train (varios minutos)...")
    start = time.perf_counter()
    model = train_word2vec(train_tokens)
    seconds = round(time.perf_counter() - start, 1)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    MODEL_INFO.write_text(
        json.dumps({"info": info, "seconds": seconds}, indent=2),
        encoding="utf-8",
    )
    if verbose:
        print(f"Word2Vec guardado en {MODEL_PATH} ({seconds:.0f} s).")
    return model, info, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--level", type=int, choices=(1, 2), default=2,
                        help="Nivel de la etiqueta EuroSciVoc.")
    args = parser.parse_args()
    code_column = f"label_code_l{args.level}"
    name_column = f"label_name_l{args.level}"

    table_search, table_per_class = TABLE_SEARCH, TABLE_PER_CLASS
    table_oov, run_log, pred_val = TABLE_OOV, RUN_LOG, PRED_VAL
    if args.level == 1:
        table_search = Path("results/tables/w2v_lr_l1_validation_search.csv")
        table_per_class = Path("results/tables/w2v_lr_l1_best_per_class_val.csv")
        table_oov = Path("results/tables/w2v_l1_oov_by_split.csv")
        run_log = Path("results/runs/w2v_lr_l1_run.json")
        pred_val = Path("results/predictions/w2v_lr_l1_val.csv")
    outputs = [table_search, table_per_class, table_oov, run_log, pred_val]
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

    provenance = build_provenance(split_df, tokens, level=args.level)
    train_tokens = [tokens[str(pid)] for pid in train["projectID"]]
    val_tokens = [tokens[str(pid)] for pid in val["projectID"]]
    y_train = train[code_column].astype(str).to_numpy()
    y_val = val[code_column].astype(str).to_numpy()

    w2v, w2v_info, w2v_seconds = load_or_train(train_tokens, token_signature)
    print(f"Vocabulario de Word2Vec: {len(w2v.wv)} palabras, "
          f"dimensión {w2v.wv.vector_size}")

    X_train, train_stats = doc_vectors(train_tokens, w2v.wv)
    X_val, val_stats = doc_vectors(val_tokens, w2v.wv)
    oov = pd.DataFrame([
        {"split": "train", **train_stats},
        {"split": "val", **val_stats},
    ])
    oov["oov_rate"] = oov["oov_rate"].round(4)
    print("\nOOV por partición:")
    print(oov.to_string(index=False))

    grid = QUICK_GRID if args.quick else GRID
    print()
    results, best = run_search(X_train, y_train, X_val, y_val, grid)

    print("\nMEJOR CONFIGURACIÓN (macro-F1 de validación)")
    print(pd.Series(best["row"]).to_string())

    if args.quick:
        print("\nPrueba corta: no se guardan resultados.")
        return

    # Verificación independiente con el evaluador común, alineado por ID.
    val_ids = val["projectID"].astype(str).to_numpy()
    labels = sorted(set(y_train), key=lambda code: (len(code), code))
    common_metrics, _, _ = evaluate_multiclass(
        pd.Series(y_val, index=val_ids),
        pd.Series(best["y_pred"], index=val_ids),
        labels,
    )
    for metric, value in common_metrics.items():
        if abs(value - best["row"][f"val_{metric}"]) > 0.000050001:
            raise ValueError(f"El evaluador común discrepa en {metric}.")

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(table_search, index=False)
    oov.to_csv(table_oov, index=False)

    unique_labels = split_df.drop_duplicates(code_column)
    names = dict(zip(unique_labels[code_column].astype(str),
                     unique_labels[name_column]))
    per_class_table(y_val, best["y_pred"], labels, names, level=args.level).to_csv(
        table_per_class, index=False
    )

    pd.DataFrame({
        "projectID": val["projectID"].astype(str).to_numpy(),
        f"pred_label_code_l{args.level}": best["y_pred"],
    }).to_csv(pred_val, index=False)

    run_log.write_text(json.dumps({
        "task": "T07 Word2Vec (media) + LR",
        "label_level": args.level,
        "selection": "max macro-F1 en validación",
        "test_used": False,
        "seed": SEED,
        "n_train": len(train_tokens),
        "n_val": len(val_tokens),
        "provenance": provenance,
        "logistic_regression": {"tol": LR_TOL, "max_iter": LR_MAX_ITER,
                                "threads": N_THREADS},
        "common_validation_metrics": common_metrics,
        "word2vec": {**w2v_info, "vocab_size": len(w2v.wv),
                     "train_seconds": w2v_seconds},
        "oov": oov.to_dict(orient="records"),
        "grid": {key: [str(value) for value in values]
                 for key, values in GRID.items()},
        "best": best["row"],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "gensim": w2v_info["gensim_version"],
        },
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"\nGuardado: {table_search}, {table_per_class}, {table_oov}, "
          f"{run_log}")
    print(f"Predicciones de validación (fuera de Git): {pred_val}")
    print("No se ha utilizado la partición de test.")


if __name__ == "__main__":
    main()
