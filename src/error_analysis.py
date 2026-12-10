"""Análisis de confusiones entre clases EuroSciVoc."""


def summarize_confusions(confusion):
    """Cuenta errores por par de clases y calcula su porcentaje sobre la clase real."""
    if not confusion.index.equals(confusion.columns):
        raise ValueError("Las filas y columnas deben tener los mismos códigos en orden.")

    support = confusion.sum(axis=1)
    pairs = (
        confusion.rename_axis(index="real", columns="predicha")
        .stack()
        .rename("errores")
        .reset_index()
    )
    errors = pairs.loc[
        pairs["real"].ne(pairs["predicha"]) & pairs["errores"].gt(0)
    ].copy()

    errors["soporte_real"] = errors["real"].map(support)
    errors["porcentaje_de_la_clase_real"] = 100 * errors["errores"] / errors["soporte_real"]

    return errors.sort_values(
        ["errores", "real", "predicha"], ascending=[False, True, True]
    ).reset_index(drop=True)


def summarize_l2_errors(confusion, l2_to_l1):
    """Añade a las confusiones L2 la comparación entre sus raíces."""
    for code in confusion.index:
        root = l2_to_l1.get(code)
        if not isinstance(root, str) or not root.strip():
            raise ValueError(f"Falta la raíz L1 del código L2 {code}.")

    errors = summarize_confusions(confusion)
    errors["cambia_raiz_l1"] = errors["real"].map(l2_to_l1).ne(
        errors["predicha"].map(l2_to_l1)
    )
    return errors


def summarize_alternative_labels(y_true, y_pred, all_labels, labels):
    """Auditoría descriptiva de etiquetas L2 alternativas, alineada por ID.

    No modifica la verdad oficial ni el macro-F1. all_labels contiene las
    categorías válidas únicas de cada proyecto, incluida la principal.
    Devuelve conteos y tasas agregados, sin publicar IDs ni textos.
    """
    import numpy as np
    import pandas as pd
    from src.evaluation import evaluate_multiclass

    labels = list(labels)
    evaluate_multiclass(y_true, y_pred, labels)
    if not isinstance(all_labels, pd.Series) or not all_labels.index.is_unique:
        raise ValueError("all_labels debe ser una Series con IDs únicos.")
    if len(all_labels) != len(y_true) or not y_true.index.isin(all_labels.index).all():
        raise ValueError("Los IDs de las etiquetas alternativas no coinciden.")

    pred = y_pred.reindex(y_true.index)
    alternatives = all_labels.reindex(y_true.index)
    rows = []
    for truth, guess, codes in zip(y_true, pred, alternatives):
        if not isinstance(codes, (list, tuple, np.ndarray)):
            raise ValueError("Se esperaba una lista de categorías anotadas.")
        if not all(isinstance(code, str) for code in codes):
            raise ValueError("Las categorías alternativas deben ser códigos de texto.")
        codes = set(codes)
        # Una categoría válida alternativa puede no ser nunca etiqueta principal.
        if truth not in codes or any(not code.strip() for code in codes):
            raise ValueError("Etiquetas alternativas incompatibles con la categoría principal.")
        rows.append((truth, guess == truth, guess != truth and guess in codes, len(codes) > 1))
    frame = pd.DataFrame(rows, columns=["label_code_l2", "official_correct", "alternative_hit", "multi_label"])
    records = []
    for code, part in [("ALL", frame), *[(code, frame[frame["label_code_l2"].eq(code)]) for code in labels]]:
        n = len(part)
        correct = int(part["official_correct"].sum())
        alt = int(part["alternative_hit"].sum())
        errors = n - correct
        records.append({
            "label_code_l2": code,
            "n_projects": n,
            "n_multi_label": int(part["multi_label"].sum()),
            "official_correct": correct,
            "official_errors": errors,
            "errors_matching_alternative": alt,
            "errors_not_matching_annotation": errors - alt,
            "share_errors_matching_alternative": alt / errors if errors else None,
            "share_matching_any_annotation": (correct + alt) / n if n else None,
        })
    return pd.DataFrame(records)
