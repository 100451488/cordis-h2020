"""Análisis de confusiones de nivel 2 con la jerarquía EuroSciVoc."""


def summarize_l2_errors(confusion, l2_to_l1):
    """Resume los errores de la matriz devuelta por evaluate_multiclass."""
    if not confusion.index.equals(confusion.columns):
        raise ValueError("Las filas y columnas deben tener los mismos códigos L2 en orden.")

    for code in confusion.index:
        root = l2_to_l1.get(code)
        if not isinstance(root, str) or not root.strip():
            raise ValueError(f"Falta la raíz L1 del código L2 {code}.")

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
    errors["cambia_raiz_l1"] = errors["real"].map(l2_to_l1).ne(
        errors["predicha"].map(l2_to_l1)
    )

    return errors.sort_values(
        ["errores", "real", "predicha"], ascending=[False, True, True]
    ).reset_index(drop=True)
