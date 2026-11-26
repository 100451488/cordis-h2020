"""Métricas comunes para clasificación de proyectos en un nivel de EuroSciVoc."""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def evaluate_multiclass(y_true, y_pred, labels):
    """Evalúa dos Series indexadas por projectID usando códigos de clase de texto.

    labels fija el orden y el universo de clases del nivel evaluado.
    Devuelve métricas globales, una tabla por clase y la matriz de confusión.
    """
    labels = list(labels)
    if not labels or any(not isinstance(code, str) or not code.strip() for code in labels):
        raise ValueError("Se necesita una lista de códigos de clase de texto.")
    if len(set(labels)) != len(labels):
        raise ValueError("Hay clases duplicadas en labels.")

    for name, series in [("y_true", y_true), ("y_pred", y_pred)]:
        if not isinstance(series, pd.Series):
            raise TypeError(f"{name} debe ser una Series indexada por projectID.")
        if series.empty or series.index.hasnans or not series.index.is_unique:
            raise ValueError(f"Revisa los projectID de {name}: vacíos, ausentes o duplicados.")
        if not series.isin(labels).all():
            raise ValueError(f"{name} contiene etiquetas ausentes o ajenas a labels.")

    if len(y_true) != len(y_pred) or not y_true.index.isin(y_pred.index).all():
        raise ValueError("Los conjuntos de projectID de y_true e y_pred son distintos.")

    y_pred = y_pred.reindex(y_true.index)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(labels, name="label_code"),
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
    }
    confusion = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=pd.Index(labels, name="real"),
        columns=pd.Index(labels, name="predicha"),
    )
    return metrics, per_class, confusion
