"""Evalúa predicciones L1 o L2 contra la partición común de validación."""

from src.evaluate_predictions import evaluate_predictions, run_cli
from src.load_splits import load_splits


def evaluate_validation(csv_path, split_df, labels, prediction_column=None, *, level=2):
    """Devuelve métricas globales, métricas por clase y matriz de confusión de validación."""
    return evaluate_predictions(
        csv_path, split_df, labels, prediction_column, level=level, partition="val"
    )


def main():
    run_cli("val", load_splits)


if __name__ == "__main__":
    main()
