"""Baseline de clase mayoritaria (T05).

La clase mayoritaria se calcula únicamente con la partición de
entrenamiento y se predice para todos los proyectos de validación.
No se lee ni se evalúa la partición de test.

Uso, desde la raíz del proyecto:

    python -m src.baseline
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


OUTPUT_PATH = Path("results/predictions/baseline_val.csv")


def majority_class(train_labels):
    """Devuelve la etiqueta más frecuente de entrenamiento.

    Si hubiera un empate, se elige el código menor para que el
    resultado no dependa del orden de las filas.
    """
    labels = pd.Series(train_labels, dtype="string")

    if labels.empty:
        raise ValueError("La partición de entrenamiento está vacía.")

    if labels.isna().any():
        raise ValueError("Hay etiquetas ausentes en entrenamiento.")

    counts = labels.value_counts()
    tied = counts[counts == counts.max()].index
    return min(tied, key=lambda code: (len(code), code))


def baseline_predictions(split_df, level=2):
    """Calcula la clase mayoritaria de train y la predice en validación."""
    label_column = f"label_code_l{level}"

    train = split_df[split_df["split"] == "train"]
    val = split_df[split_df["split"] == "val"]

    if val.empty:
        raise ValueError("La partición de validación está vacía.")

    majority = majority_class(train[label_column].astype(str))

    predictions = pd.DataFrame({
        "projectID": val["projectID"].astype(str).to_numpy(),
        f"pred_label_code_l{level}": majority,
    })

    return majority, predictions, val[label_column].astype(str).to_numpy()


def main():
    from src.load_splits import load_splits

    split_df = load_splits()
    majority, predictions, y_val = baseline_predictions(split_df, level=2)

    train = split_df[split_df["split"] == "train"]
    name = train.loc[
        train["label_code_l2"].astype(str) == majority, "label_name_l2"
    ].iloc[0]
    train_count = int((train["label_code_l2"].astype(str) == majority).sum())

    y_pred = predictions["pred_label_code_l2"].to_numpy()
    accuracy = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Ya existe {OUTPUT_PATH}. Revísalo antes de sobrescribirlo."
        )
    predictions.to_csv(OUTPUT_PATH, index=False)

    print("BASELINE DE CLASE MAYORITARIA (nivel 2)")
    print(f"Proyectos en train: {len(train)}")
    print(f"Clase mayoritaria: {majority} ({name}), "
          f"{train_count} proyectos en train "
          f"({train_count / len(train):.2%})")
    print(f"Proyectos de validación predichos: {len(predictions)}")
    print(f"Clases en validación: {pd.Series(y_val).nunique()}")
    print(f"Accuracy en validación: {accuracy:.4f}")
    print(f"Macro-F1 en validación: {macro_f1:.4f}")
    print(f"Predicciones guardadas en: {OUTPUT_PATH} (fuera de Git)")
    print("No se ha utilizado la partición de test.")


if __name__ == "__main__":
    main()
