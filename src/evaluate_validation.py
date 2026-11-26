"""Evalúa predicciones L2 contra la partición común de validación."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation import evaluate_multiclass
from src.load_splits import load_splits


def evaluate_validation(csv_path, split_df, labels, prediction_column="pred_label_code_l2"):
    """Lee un CSV de predicciones y devuelve métricas sobre los proyectos de val."""
    if prediction_column == "projectID":
        raise ValueError("La columna de predicción debe ser distinta de projectID.")

    predictions = pd.read_csv(
        csv_path,
        usecols=["projectID", prediction_column],
        dtype="string",
        keep_default_na=False,
    )
    if predictions["projectID"].str.strip().eq("").any():
        raise ValueError("El CSV contiene un projectID vacío.")

    validation = split_df.loc[
        split_df["split"].eq("val"), ["projectID", "label_code_l2"]
    ].copy()
    validation["projectID"] = validation["projectID"].astype("string")

    truth = validation.set_index("projectID")["label_code_l2"]
    predicted = predictions.set_index("projectID")[prediction_column]
    return evaluate_multiclass(truth, predicted, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="CSV con projectID y la predicción L2.")
    parser.add_argument("--prediction-column", default="pred_label_code_l2")
    args = parser.parse_args()

    split_df = load_splits()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    maps_path = Path(config["paths"]["processed"]) / "class_maps.json"
    maps = json.loads(maps_path.read_text(encoding="utf-8"))
    labels = maps["level2"]["index_to_code"]

    metrics, per_class, _ = evaluate_validation(
        args.csv_path, split_df, labels, args.prediction_column
    )
    print(f"Proyectos de validación: {int(per_class['support'].sum())}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro-F1: {metrics['macro_f1']:.6f}")


if __name__ == "__main__":
    main()
