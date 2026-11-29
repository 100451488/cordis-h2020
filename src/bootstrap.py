"""Comparación pareada de macro-F1 mediante remuestreo de grupos de resúmenes."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.evaluation import evaluate_multiclass


def paired_group_bootstrap(y_true, pred_a, pred_b, groups, labels, *, repetitions=2000, seed=42):
    """Devuelve la diferencia observada A - B, su IC percentil y las réplicas.

    Las cuatro Series se indexan por projectID. La lista de clases permanece
    fija en todas las réplicas, incluso cuando alguna clase queda sin soporte.
    """
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("Se necesitan al menos dos repeticiones.")

    labels = list(labels)
    metrics_a, _, _ = evaluate_multiclass(y_true, pred_a, labels)
    metrics_b, _, _ = evaluate_multiclass(y_true, pred_b, labels)

    if not isinstance(groups, pd.Series):
        raise TypeError("groups debe ser una Series indexada por projectID.")
    if not groups.index.is_unique or groups.index.hasnans:
        raise ValueError("Hay projectID duplicados o ausentes en groups.")
    if len(groups) != len(y_true) or not y_true.index.isin(groups.index).all():
        raise ValueError("Los projectID de groups no coinciden con los de y_true.")

    groups = groups.reindex(y_true.index)
    if not groups.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Cada proyecto debe tener un summary_group de texto no vacío.")

    # Ordenar los nombres hace que el sorteo sea reproducible al reordenar filas.
    group_index, group_names = pd.factorize(groups, sort=True)
    n_groups = len(group_names)
    if n_groups < 2:
        raise ValueError("Se necesitan al menos dos grupos distintos.")

    # Codificar una sola vez conserva el orden de clases fijado por el equipo.
    codes = pd.Index(labels)
    truth = codes.get_indexer(y_true)
    prediction_a = codes.get_indexer(pred_a.reindex(y_true.index))
    prediction_b = codes.get_indexer(pred_b.reindex(y_true.index))
    class_indices = np.arange(len(labels))

    def macro_f1(prediction, weights):
        return f1_score(
            truth, prediction, labels=class_indices, average="macro",
            sample_weight=weights, zero_division=0,
        )

    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions)
    for i in range(repetitions):
        drawn = rng.integers(n_groups, size=n_groups)
        group_counts = np.bincount(drawn, minlength=n_groups)
        project_weights = group_counts[group_index]
        differences[i] = macro_f1(prediction_a, project_weights) - macro_f1(
            prediction_b, project_weights
        )

    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "observed_delta": metrics_a["macro_f1"] - metrics_b["macro_f1"],
        "ci95_low": float(lower),
        "ci95_high": float(upper),
        "replicates": differences,
    }
