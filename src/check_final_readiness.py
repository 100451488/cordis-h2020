"""Inventario y verificación previa a evaluación. Nunca calcula métricas.

Por defecto solo comprueba existencia de archivos; --verify requiere
acuerdo autorizado y comprueba IDs, códigos de salida y procedencia.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from src.check_split_identity import canonical_sha256
from src.collect_final_provenance import prediction_paths
from src.run_final_test_evaluation import FINAL_TEST_MODELS, SPLIT_SHA, validate_provenance


def verify_prediction_csv(path, level, expected_ids, allowed_codes):
    column = f"pred_label_code_l{level}"
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    if list(frame.columns) != ["projectID", column]:
        raise ValueError(f"{path.name}: columnas incorrectas.")
    ids = frame["projectID"]
    if ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError(f"{path.name}: IDs vacíos o duplicados.")
    if len(frame) != len(expected_ids) or set(ids) != set(expected_ids):
        raise ValueError(f"{path.name}: cobertura de IDs incorrecta.")
    if not frame[column].isin(allowed_codes).all():
        raise ValueError(f"{path.name}: códigos de predicción no válidos.")
    return len(frame)


def check_all(paths, records, expected_ids, labels):
    validated = validate_provenance(records, paths)
    counts = {}
    for spec in FINAL_TEST_MODELS:
        key, level = spec["model_key"], spec["level"]
        counts[key] = verify_prediction_csv(paths[key], level, expected_ids, labels[level])
    return counts, validated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--provenance-json", type=Path, default=Path("results/predictions/final_provenance.json"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--confirm-frozen", action="store_true")
    parser.add_argument("--decision-commit")
    args = parser.parse_args()
    paths = prediction_paths(args.predictions_dir)
    missing = []
    for key, path in paths.items():
        exists = path.is_file()
        print(f"[{'PRESENTE' if exists else 'PENDIENTE'}] {key}")
        if not exists:
            missing.append(key)
    print(f"Inventario: {len(paths) - len(missing)}/{len(paths)} archivos presentes.")
    print("Procedencia:", "presente" if args.provenance_json.is_file() else "pendiente")
    if not args.verify:
        print("Solo inventario: no se abrieron predicciones ni datos.")
        return
    if not args.confirm_frozen or not args.decision_commit or not re.fullmatch(r"[0-9a-f]{40}", args.decision_commit):
        parser.error("--verify requiere acuerdo #27, --confirm-frozen y SHA completo en --decision-commit.")
    if missing:
        raise FileNotFoundError("Faltan modelos: " + ", ".join(missing))
    subprocess.run(["git", "merge-base", "--is-ancestor", args.decision_commit, "HEAD"], check=True)
    assignments = Path("data/splits/assignments.csv")
    digest, n = canonical_sha256(assignments)
    if digest != SPLIT_SHA or n != 31982:
        raise ValueError("Huella de partición incorrecta.")
    frame = pd.read_csv(assignments, usecols=["projectID", "split"], dtype="string", keep_default_na=False)
    if frame["projectID"].duplicated().any() or frame["projectID"].str.strip().eq("").any():
        raise ValueError("IDs de asignación incorrectos.")
    if frame["split"].value_counts().to_dict() != {"train": 22388, "val": 4799, "test": 4795}:
        raise ValueError("Tamaños de partición incorrectos.")
    expected_ids = set(frame.loc[frame["split"].eq("test"), "projectID"])
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    maps = json.loads((Path(config["paths"]["processed"]) / "class_maps.json").read_text(encoding="utf-8"))
    labels = {level: [str(x) for x in maps[f"level{level}"]["index_to_code"]] for level in (1, 2)}
    if len(set(labels[1])) != 6 or len(set(labels[2])) != 39:
        raise ValueError("Universo de clases incorrecto.")
    records = json.loads(args.provenance_json.read_text(encoding="utf-8"))
    counts, _ = check_all(paths, records, expected_ids, labels)
    for key, n in counts.items():
        print(f"[OK] {key}: {n} IDs y SHA256 verificados.")
    print("PREFLIGHT_OK: 16 modelos. No se han calculado métricas ni leído etiquetas para compararlas.")


if __name__ == "__main__":
    main()
