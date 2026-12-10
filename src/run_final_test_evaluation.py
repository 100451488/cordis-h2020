"""Evaluación consolidada y bootstrap pareado por grupos sobre el conjunto de test.

Lee las predicciones de los 6 modelos acordados en DECISIONES.md, aplica el
evaluador oficial (`src.evaluate_test.evaluate_test`) y calcula los tres
intervalos de confianza pareados por grupos de resúmenes (`src.bootstrap`).

Artefactos agregados generados (aptos para subir a Git; nunca incluyen filas por proyecto):
- results/tables/test_summary.csv
- results/tables/<model_key>_test_per_class.csv
- results/tables/finetuning_l2_test_confusion.csv
- results/tables/finetuning_l2_test_errors.csv
- results/tables/test_bootstrap_comparisons.csv
- results/runs/test_evaluation_run.json

Uso desde la raíz del proyecto:
    python -m src.run_final_test_evaluation --predictions-dir results/predictions
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.bootstrap import paired_group_bootstrap
from src.error_analysis import summarize_l2_errors
from src.evaluate_test import evaluate_test

FINAL_TEST_MODELS = [
    {"model_key": "finetuning_l2", "task": "Básica L2 (39 clases) — DistilBERT fine-tuning", "level": 2, "filename": "finetuning_l2_test.csv"},
    {"model_key": "finetuning_l1", "task": "Control directo L1 (6 raíces) — DistilBERT fine-tuning", "level": 1, "filename": "finetuning_l1_test.csv"},
    {"model_key": "tfidf_lr_l1", "task": "Comparador directo L1 (6 raíces) — TF-IDF + LR", "level": 1, "filename": "tfidf_lr_l1_test.csv"},
    {"model_key": "extension_text_l2", "task": "Extensión L2 — Solo texto (TF-IDF + LR)", "level": 2, "filename": "extension_text_l2_test.csv"},
    {"model_key": "extension_combined_l2", "task": "Extensión L2 — Texto + metadatos (LR)", "level": 2, "filename": "extension_combined_l2_test.csv"},
    {"model_key": "extension_metadata_l2", "task": "Extensión L2 — Solo metadatos (LR)", "level": 2, "filename": "extension_metadata_l2_test.csv"},
]

BOOTSTRAP_PAIRS = [
    {
        "comparison": "finetuning_l2_minus_tfidf_l2",
        "description": "DistilBERT fine-tuning L2 menos TF-IDF + LR L2 (referencia extensión)",
        "level": 2,
        "model_a": "finetuning_l2",
        "model_b": "extension_text_l2",
    },
    {
        "comparison": "finetuning_l1_minus_tfidf_l1",
        "description": "DistilBERT fine-tuning L1 menos TF-IDF + LR L1 directo",
        "level": 1,
        "model_a": "finetuning_l1",
        "model_b": "tfidf_lr_l1",
    },
    {
        "comparison": "combined_l2_minus_text_l2",
        "description": "Texto + metadatos L2 menos solo texto L2",
        "level": 2,
        "model_a": "extension_combined_l2",
        "model_b": "extension_text_l2",
    },
]


def _load_pred_series(csv_path: Path, level: int) -> pd.Series:
    pred_col = f"pred_label_code_l{level}"
    frame = pd.read_csv(
        csv_path,
        usecols=["projectID", pred_col],
        dtype="string",
        keep_default_na=False,
    )
    return frame.set_index("projectID")[pred_col]


def evaluate_all_test_predictions(
    split_df: pd.DataFrame,
    labels_by_level: dict[int, list[str]],
    names_by_level: dict[int, dict[str, str]],
    hierarchy_l2_to_l1: dict[str, str],
    prediction_paths: dict[str, Path],
    *,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict:
    """Evalúa los 6 modelos y calcula las 3 comparaciones bootstrap en memoria."""
    missing_keys = [spec["model_key"] for spec in FINAL_TEST_MODELS if spec["model_key"] not in prediction_paths]
    if missing_keys:
        raise ValueError(f"Faltan rutas de predicciones para: {missing_keys}")

    test_subset = split_df.loc[split_df["split"].eq("test")].copy()
    test_subset["projectID"] = test_subset["projectID"].astype("string")
    test_indexed = test_subset.set_index("projectID")
    groups = test_indexed["summary_group"].astype(str)

    summary_rows = []
    per_class_tables: dict[str, pd.DataFrame] = {}
    pred_series_map: dict[str, pd.Series] = {}
    l2_winner_confusion = None
    l2_winner_errors = None
    l2_error_summary = None

    for spec in FINAL_TEST_MODELS:
        key = spec["model_key"]
        level = spec["level"]
        labels = [str(c) for c in labels_by_level[level]]
        csv_path = Path(prediction_paths[key])
        if not csv_path.is_file():
            raise FileNotFoundError(f"No se encontró el archivo de predicciones: {csv_path}")

        metrics, per_class, confusion = evaluate_test(csv_path, split_df, labels, level=level)
        pred_series = _load_pred_series(csv_path, level)
        pred_series_map[key] = pred_series

        truth = test_indexed[f"label_code_l{level}"].astype(str)
        aligned_pred = pred_series.reindex(truth.index).astype(str)
        weighted_f1 = float(f1_score(truth, aligned_pred, labels=labels, average="weighted", zero_division=0))
        balanced_acc = float(balanced_accuracy_score(truth, aligned_pred))

        summary_rows.append(
            {
                "model_key": key,
                "task": spec["task"],
                "level": level,
                "n_test": int(per_class["support"].sum()),
                "accuracy": float(metrics["accuracy"]),
                "macro_f1": float(metrics["macro_f1"]),
                "weighted_f1": weighted_f1,
                "balanced_accuracy": balanced_acc,
            }
        )

        pc_df = per_class.reset_index().rename(columns={"index": f"label_code_l{level}"})
        if f"label_code_l{level}" not in pc_df.columns:
            pc_df = pc_df.rename(columns={pc_df.columns[0]: f"label_code_l{level}"})
        pc_df[f"label_code_l{level}"] = pc_df[f"label_code_l{level}"].astype(str)
        pc_df.insert(
            1,
            f"label_name_l{level}",
            [names_by_level[level].get(code, "") for code in pc_df[f"label_code_l{level}"]],
        )
        per_class_tables[key] = pc_df

        if key == "finetuning_l2":
            l2_winner_confusion = confusion
            l2_winner_errors = summarize_l2_errors(confusion, hierarchy_l2_to_l1)
            total_errors = int(l2_winner_errors["errores"].sum())
            cross_root = int(l2_winner_errors.loc[l2_winner_errors["cambia_raiz_l1"], "errores"].sum())
            same_root = total_errors - cross_root
            l2_error_summary = {
                "total_errors": total_errors,
                "same_root_l1_errors": same_root,
                "cross_root_l1_errors": cross_root,
                "cross_root_share": round(cross_root / total_errors, 6) if total_errors else 0.0,
            }

    bootstrap_rows = []
    for pair in BOOTSTRAP_PAIRS:
        level = pair["level"]
        labels = [str(c) for c in labels_by_level[level]]
        truth = test_indexed[f"label_code_l{level}"].astype("string")
        res = paired_group_bootstrap(
            truth,
            pred_series_map[pair["model_a"]],
            pred_series_map[pair["model_b"]],
            groups,
            labels,
            repetitions=repetitions,
            seed=seed,
        )
        bootstrap_rows.append(
            {
                "comparison": pair["comparison"],
                "description": pair["description"],
                "level": level,
                "model_a": pair["model_a"],
                "model_b": pair["model_b"],
                "n_groups": int(groups.nunique()),
                "repetitions": int(repetitions),
                "seed": int(seed),
                "observed_delta_macro_f1": float(res["observed_delta"]),
                "ci95_low": float(res["ci95_low"]),
                "ci95_high": float(res["ci95_high"]),
            }
        )

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "per_class_tables": per_class_tables,
        "l2_winner_confusion": l2_winner_confusion,
        "l2_winner_errors": l2_winner_errors,
        "l2_error_summary": l2_error_summary,
        "bootstrap_df": pd.DataFrame(bootstrap_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directorio que contiene los 6 CSV *_test.csv.",
    )
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Sobrescribe resultados agregados de test existentes.")
    args = parser.parse_args()

    manifest_path = args.runs_dir / "test_evaluation_run.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"Ya existe {manifest_path}. Usa --force para sobrescribir.")

    from src.load_splits import load_splits

    split_df = load_splits()
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    processed_dir = Path(config["paths"]["processed"])
    maps = json.loads((processed_dir / "class_maps.json").read_text(encoding="utf-8"))
    hierarchy = json.loads((processed_dir / "hierarchy_l2_to_l1.json").read_text(encoding="utf-8"))

    labels_by_level = {
        1: [str(c) for c in maps["level1"]["index_to_code"]],
        2: [str(c) for c in maps["level2"]["index_to_code"]],
    }
    names_by_level = {}
    for lvl in (1, 2):
        u = split_df.drop_duplicates(f"label_code_l{lvl}")
        names_by_level[lvl] = dict(zip(u[f"label_code_l{lvl}"].astype(str), u[f"label_name_l{lvl}"].astype(str)))

    prediction_paths = {
        spec["model_key"]: args.predictions_dir / spec["filename"] for spec in FINAL_TEST_MODELS
    }

    output = evaluate_all_test_predictions(
        split_df,
        labels_by_level,
        names_by_level,
        hierarchy,
        prediction_paths,
        repetitions=args.repetitions,
        seed=args.seed,
    )

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.tables_dir / "test_summary.csv"
    output["summary_df"].to_csv(summary_path, index=False)

    for key, pc_df in output["per_class_tables"].items():
        pc_df.to_csv(args.tables_dir / f"{key}_test_per_class.csv", index=False)

    output["l2_winner_confusion"].to_csv(args.tables_dir / "finetuning_l2_test_confusion.csv")
    output["l2_winner_errors"].to_csv(args.tables_dir / "finetuning_l2_test_errors.csv", index=False)

    bootstrap_path = args.tables_dir / "test_bootstrap_comparisons.csv"
    output["bootstrap_df"].to_csv(bootstrap_path, index=False)

    manifest = {
        "task": "Evaluación final única en test (4.795 proyectos)",
        "test_used": True,
        "seed": args.seed,
        "bootstrap_repetitions": args.repetitions,
        "models": output["summary_df"].to_dict(orient="records"),
        "l2_winner_error_breakdown": output["l2_error_summary"],
        "bootstrap_comparisons": output["bootstrap_df"].to_dict(orient="records"),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RESUMEN FINAL EN TEST ===")
    print(output["summary_df"][["model_key", "level", "n_test", "accuracy", "macro_f1"]].to_string(index=False))
    print("\n=== BOOTSTRAP PAREADO POR GRUPOS (IC 95 %) ===")
    print(output["bootstrap_df"][["comparison", "observed_delta_macro_f1", "ci95_low", "ci95_high"]].to_string(index=False))
    print("\n=== DESGLOSE DE ERRORES L2 (GANADOR FINE-TUNING) ===")
    print(json.dumps(output["l2_error_summary"], indent=2, ensure_ascii=False))
    print(f"\nManifiesto guardado en: {manifest_path}")


if __name__ == "__main__":
    main()