"""Evaluación consolidada y bootstrap pareado por grupos sobre el conjunto de test.

Lee las predicciones de los 16 modelos fijados antes de test, aplica el
evaluador oficial (`src.evaluate_test.evaluate_test`) y calcula los tres
intervalos de confianza pareados por grupos de resúmenes (`src.bootstrap`).

Artefactos agregados generados (aptos para subir a Git; nunca incluyen filas por proyecto):
- results/tables/test_summary.csv
- results/tables/<model_key>_test_per_class.csv
- results/tables/<model_key>_test_confusion.csv (L1 y L2)
- results/tables/test_summary_l1.csv, test_summary_l2.csv, test_extension_comparison.csv
- results/tables/finetuning_l2_test_alternative_labels.csv
- results/tables/finetuning_l2_projected_l1_test_{per_class,confusion}.csv
- results/tables/finetuning_l2_test_errors.csv
- results/tables/test_bootstrap_comparisons.csv
- results/runs/test_evaluation_run.json

Uso desde la raíz del proyecto:
    python -m src.run_final_test_evaluation --confirm-frozen --decision-commit SHA --provenance-json results/predictions/final_provenance.json
"""

from __future__ import annotations

import argparse
import json
import hashlib
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.bootstrap import paired_group_bootstrap
from src.error_analysis import summarize_l2_errors, summarize_alternative_labels
from src.evaluation import evaluate_multiclass
from src.check_split_identity import canonical_sha256
from src.evaluate_test import evaluate_test

FINAL_TEST_MODELS = [
    {"model_key": "finetuning_l2", "task": "Básica L2 (39 clases) — DistilBERT fine-tuning", "level": 2, "filename": "finetuning_l2_test.csv"},
    {"model_key": "finetuning_l1", "task": "Control directo L1 (6 raíces) — DistilBERT fine-tuning", "level": 1, "filename": "finetuning_l1_test.csv"},
    {"model_key": "tfidf_lr_l1", "task": "Comparador directo L1 (6 raíces) — TF-IDF + LR", "level": 1, "filename": "tfidf_lr_l1_test.csv"},
    {"model_key": "extension_text_l2", "task": "Extensión L2 — Solo texto (TF-IDF + LR)", "level": 2, "filename": "extension_text_l2_test.csv"},
    {"model_key": "extension_combined_l2", "task": "Extensión L2 — Texto + metadatos (LR)", "level": 2, "filename": "extension_combined_l2_test.csv"},
    {"model_key": "extension_metadata_l2", "task": "Extensión L2 — Solo metadatos (LR)", "level": 2, "filename": "extension_metadata_l2_test.csv"},
    {"model_key": "baseline_l1", "task": "Baseline mayoritario L1", "level": 1, "filename": "baseline_l1_test.csv"},
    {"model_key": "baseline_l2", "task": "Baseline mayoritario L2", "level": 2, "filename": "baseline_l2_test.csv"},
    {"model_key": "tfidf_lr_l2", "task": "TF-IDF + LR L2 (referencia original)", "level": 2, "filename": "tfidf_lr_l2_test.csv"},
    {"model_key": "w2v_lr_l1", "task": "Word2Vec + LR L1", "level": 1, "filename": "w2v_lr_l1_test.csv"},
    {"model_key": "w2v_lr_l2", "task": "Word2Vec + LR L2", "level": 2, "filename": "w2v_lr_l2_test.csv"},
    {"model_key": "context_lr_l1", "task": "DistilBERT congelado + LR L1", "level": 1, "filename": "context_lr_l1_test.csv"},
    {"model_key": "context_lr_l2", "task": "DistilBERT congelado + LR L2", "level": 2, "filename": "context_lr_l2_test.csv"},
    {"model_key": "mlp_tfidf_l2", "task": "TF-IDF + MLP L2", "level": 2, "filename": "mlp_tfidf_l2_test.csv"},
    {"model_key": "mlp_w2v_l2", "task": "Word2Vec + MLP L2", "level": 2, "filename": "mlp_w2v_l2_test.csv"},
    {"model_key": "mlp_context_l2", "task": "DistilBERT congelado + MLP L2", "level": 2, "filename": "mlp_context_l2_test.csv"},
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
    """Evalúa los 16 modelos y las 3 comparaciones fijadas, en memoria."""
    missing_keys = [spec["model_key"] for spec in FINAL_TEST_MODELS
                    if spec["model_key"] not in prediction_paths or not Path(prediction_paths[spec["model_key"]]).is_file()]
    if missing_keys:
        raise ValueError(f"Faltan rutas de predicciones para: {missing_keys}")

    test_subset = split_df.loc[split_df["split"].eq("test")].copy()
    test_subset["projectID"] = test_subset["projectID"].astype("string")
    test_indexed = test_subset.set_index("projectID")
    if test_indexed.index.hasnans or not test_indexed.index.is_unique or (test_indexed.index.str.strip() == "").any():
        raise ValueError("IDs de test ausentes o duplicados.")
    groups = test_indexed["summary_group"]
    if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
        raise ValueError("Grupos de resúmenes ausentes.")
    groups = groups.astype(str)

    summary_rows = []
    per_class_tables: dict[str, pd.DataFrame] = {}
    pred_series_map: dict[str, pd.Series] = {}
    confusion_tables = {}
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
        confusion_tables[key] = confusion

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

    truth_l2 = test_indexed["label_code_l2"].astype(str)
    alternative_labels = summarize_alternative_labels(
        truth_l2, pred_series_map["finetuning_l2"],
        test_indexed["all_label_codes_l2"], labels_by_level[2],
    )
    # Control jerárquico adicional, separado del modelo directo L1.
    projected = pred_series_map["finetuning_l2"].map(hierarchy_l2_to_l1)
    projected_metrics, projected_pc, projected_cm = evaluate_multiclass(
        test_indexed["label_code_l1"].astype(str), projected, labels_by_level[1],
    )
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
        "confusion_tables": confusion_tables,
        "alternative_labels": alternative_labels,
        "projected_l1_metrics": projected_metrics,
        "projected_l1_per_class": projected_pc,
        "projected_l1_confusion": projected_cm,
        "l2_winner_confusion": l2_winner_confusion,
        "l2_winner_errors": l2_winner_errors,
        "l2_error_summary": l2_error_summary,
        "bootstrap_df": pd.DataFrame(bootstrap_rows),
    }


SPLIT_SHA = "ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_provenance(records, paths):
    """Exige un commit y el hash del CSV de cada productor; no publica rutas privadas."""
    if not isinstance(records, dict) or set(records) != set(paths):
        raise ValueError("El manifiesto de procedencia debe identificar exactamente los 16 modelos.")
    clean = {}
    for key, path in paths.items():
        record = records[key]
        if not isinstance(record, dict):
            raise ValueError(f"Procedencia inválida de {key}")
        commit = record.get("inference_commit", "")
        expected = record.get("prediction_sha256", "")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError(f"Commit de inferencia inválido de {key}")
        actual = sha256_file(path)
        if expected != actual:
            raise ValueError(f"SHA256 de predicciones distinto de {key}")
        clean[key] = {"inference_commit": commit, "prediction_sha256": actual}
        for field in ("checkpoint_sha256", "validation_reference_sha256"):
            if field in record:
                value = record[field]
                if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                    raise ValueError(f"{field} inválido de {key}")
                clean[key][field] = value
        if key.startswith("finetuning_") or key.startswith("mlp_"):
            if "checkpoint_sha256" not in clean[key]:
                raise ValueError(f"Falta hash del checkpoint de {key}")
    return clean


def build_output_tables(output):
    """Solo tablas agregadas. Mantiene los nombres acordados con la PR #29."""
    summary = output["summary_df"]
    tables = {
        "test_summary.csv": (summary, False),
        "test_summary_l1.csv": (summary[summary["level"].eq(1)], False),
        "test_summary_l2.csv": (summary[summary["level"].eq(2)], False),
        "test_extension_comparison.csv": (summary[summary["model_key"].str.startswith("extension_")], False),
        "test_bootstrap_comparisons.csv": (output["bootstrap_df"], False),
        "finetuning_l2_test_errors.csv": (output["l2_winner_errors"], False),
        "finetuning_l2_test_alternative_labels.csv": (output["alternative_labels"], False),
        "finetuning_l2_projected_l1_test_per_class.csv": (output["projected_l1_per_class"], True),
        "finetuning_l2_projected_l1_test_confusion.csv": (output["projected_l1_confusion"], True),
    }
    for key, frame in output["per_class_tables"].items():
        tables[f"{key}_test_per_class.csv"] = (frame, False)
    for key, frame in output["confusion_tables"].items():
        tables[f"{key}_test_confusion.csv"] = (frame, True)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--confirm-frozen", action="store_true", help="Solo tras cerrar #27.")
    parser.add_argument("--decision-commit", help="SHA del commit que contiene el acuerdo aprobado.")
    parser.add_argument("--provenance-json", type=Path, help="Manifiesto privado de productores y hashes.")
    args = parser.parse_args()
    if not args.confirm_frozen or not args.decision_commit or not args.provenance_json:
        parser.error("Test reservado: requiere acuerdo #27, --confirm-frozen, --decision-commit y --provenance-json.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.decision_commit):
        parser.error("--decision-commit debe ser un SHA completo.")
    subprocess.run(["git", "merge-base", "--is-ancestor", args.decision_commit, "HEAD"], check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        raise RuntimeError("Guardar los cambios de código antes de ejecutar la evaluación oficial.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    manifest_path = args.runs_dir / "test_evaluation_run.json"
    if manifest_path.exists():
        raise FileExistsError(f"Ya existe {manifest_path}; no sobrescribir la evaluación oficial.")

    prediction_paths = {spec["model_key"]: args.predictions_dir / spec["filename"] for spec in FINAL_TEST_MODELS}
    missing = [key for key, path in prediction_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Faltan predicciones para: {', '.join(missing)}")
    records = json.loads(args.provenance_json.read_text(encoding="utf-8"))
    provenance = validate_provenance(records, prediction_paths)

    from src.load_splits import load_splits
    split_df = load_splits()
    digest, n = canonical_sha256("data/splits/assignments.csv")
    if digest != SPLIT_SHA or n != 31982:
        raise ValueError("La partición no coincide con la huella común.")
    counts = split_df["split"].value_counts().to_dict()
    if counts != {"train": 22388, "val": 4799, "test": 4795}:
        raise ValueError(f"Tamaños de partición incorrectos: {counts}")
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    processed_dir = Path(config["paths"]["processed"])
    maps = json.loads((processed_dir / "class_maps.json").read_text(encoding="utf-8"))
    hierarchy = json.loads((processed_dir / "hierarchy_l2_to_l1.json").read_text(encoding="utf-8"))
    labels = {level: [str(c) for c in maps[f"level{level}"]["index_to_code"]] for level in (1, 2)}
    names = {level: maps[f"level{level}"]["code_to_name"] for level in (1, 2)}
    if len(labels[1]) != 6 or len(labels[2]) != 39:
        raise ValueError("Universo de clases incorrecto.")
    if any(hierarchy.get(c) not in labels[1] for c in labels[2]):
        raise ValueError("Jerarquía incompleta.")

    output = evaluate_all_test_predictions(split_df, labels, names, hierarchy, prediction_paths, repetitions=2000, seed=42)
    tables = build_output_tables(output)
    existing = [str(args.tables_dir / name) for name in tables if (args.tables_dir / name).exists()]
    if existing:
        raise FileExistsError("Salidas existentes, no sobrescribir: " + ", ".join(existing))
    # Verifica que nadie cambió los CSV durante la evaluación.
    validate_provenance(records, prediction_paths)

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, (frame, index) in tables.items():
        path = args.tables_dir / name
        frame.to_csv(path, index=index)
        hashes[name] = sha256_file(path)
    alternative_all = json.loads(output["alternative_labels"].iloc[[0]].to_json(orient="records"))[0]
    manifest = {
        "task": "Evaluación final completa en test (4.795 proyectos)",
        "test_used": True, "n_models": len(FINAL_TEST_MODELS),
        "split_canonical_sha256": digest, "split_counts": counts,
        "decision_commit": args.decision_commit, "evaluation_commit": commit,
        "prediction_provenance": provenance, "class_order": labels,
        "seed": 42, "bootstrap_repetitions": 2000,
        "models": output["summary_df"].to_dict(orient="records"),
        "l2_winner_error_breakdown": output["l2_error_summary"],
        "l2_winner_alternative_labels": alternative_all,
        "l2_winner_projected_l1": output["projected_l1_metrics"],
        "bootstrap_comparisons": output["bootstrap_df"].to_dict(orient="records"),
        "output_sha256": hashes,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(output["summary_df"].to_string(index=False))
    print(output["bootstrap_df"].to_string(index=False))
    print(f"Manifiesto agregado: {manifest_path}")


if __name__ == "__main__":
    main()
