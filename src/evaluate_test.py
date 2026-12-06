"""Evalúa predicciones L1 o L2 contra la partición común de test."""

from src.evaluate_predictions import evaluate_predictions, run_cli
from src.load_splits import load_splits


def evaluate_test(csv_path, split_df, labels, prediction_column=None, *, level=2):
    """Devuelve métricas globales, métricas por clase y matriz de confusión de test."""
    return evaluate_predictions(
        csv_path, split_df, labels, prediction_column, level=level, partition="test"
    )


def main():
    run_cli("test", load_splits)


if __name__ == "__main__":
    main()
