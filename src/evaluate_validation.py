"""Evalúa predicciones L1 o L2 contra la partición común de validación."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.error_analysis import summarize_confusions, summarize_l2_errors
from src.evaluation import evaluate_multiclass
from src.load_splits import load_splits


def evaluate_validation(csv_path, split_df, labels, prediction_column=None, *, level=2):
    """Lee un CSV de predicciones y devuelve métricas sobre los proyectos de val."""
    if level not in (1, 2):
        raise ValueError("El nivel debe ser 1 o 2.")
    label_column = f"label_code_l{level}"
    if prediction_column is None:
        prediction_column = f"pred_{label_column}"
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
        split_df["split"].eq("val"), ["projectID", label_column]
    ].copy()
    validation["projectID"] = validation["projectID"].astype("string")

    truth = validation.set_index("projectID")[label_column]
    predicted = predictions.set_index("projectID")[prediction_column]
    return evaluate_multiclass(truth, predicted, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="CSV con projectID y la predicción del nivel elegido.")
    parser.add_argument("--level", type=int, choices=(1, 2), default=2,
                        help="Nivel de la etiqueta EuroSciVoc (por defecto, 2).")
    parser.add_argument("--prediction-column", help="Nombre alternativo de la columna predicha.")
    parser.add_argument(
        "--errores", action="store_true",
        help="Muestra las diez confusiones más frecuentes en validación.",
    )
    args = parser.parse_args()

    split_df = load_splits()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    maps_path = Path(config["paths"]["processed"]) / "class_maps.json"
    maps = json.loads(maps_path.read_text(encoding="utf-8"))
    labels = maps[f"level{args.level}"]["index_to_code"]

    metrics, per_class, confusion = evaluate_validation(
        args.csv_path, split_df, labels, args.prediction_column, level=args.level
    )
    print(f"Proyectos de validación: {int(per_class['support'].sum())}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro-F1: {metrics['macro_f1']:.6f}")

    if args.errores:
        if args.level == 2:
            hierarchy_path = maps_path.with_name("hierarchy_l2_to_l1.json")
            hierarchy = json.loads(hierarchy_path.read_text(encoding="utf-8"))
            errors = summarize_l2_errors(confusion, hierarchy)
        else:
            errors = summarize_confusions(confusion)
        total = int(errors["errores"].sum())
        print(f"Errores L{args.level} en validación: {total}")
        if args.level == 2:
            cross_root = int(errors.loc[errors["cambia_raiz_l1"], "errores"].sum())
            print(f"De ellos, cambian de raíz L1: {cross_root}")
        if total:
            print("Confusiones más frecuentes (hasta 10):")
            print(errors.head(10).round({"porcentaje_de_la_clase_real": 1}).to_string(index=False))


if __name__ == "__main__":
    main()
