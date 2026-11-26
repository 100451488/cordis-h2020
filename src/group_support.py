"""Audita el soporte de proyectos y grupos de resúmenes por clase."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.check_split_identity import canonical_sha256
from src.load_splits import load_splits
from src.phase1 import sha256_file, write_json


def calculate_group_support(split_df):
    """Cuenta proyectos y grupos distintos por clase y partición.

    Si un resumen pertenece a proyectos con distintas etiquetas, su grupo
    puede contarse en cada una de esas clases. No se suman los grupos entre
    clases como si fueran grupos globales diferentes.
    """
    required = [
        "projectID",
        "summary_group",
        "split",
        "label_code_l2",
        "label_name_l2",
    ]

    missing = [column for column in required if column not in split_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")

    if split_df[required].isna().any().any():
        raise ValueError("Hay valores ausentes en las columnas necesarias.")

    if split_df["projectID"].astype(str).duplicated().any():
        raise ValueError("Hay projectID duplicados.")

    split_names = ["train", "val", "test"]

    if set(split_df["split"]) != set(split_names):
        raise ValueError("Falta alguna partición o hay nombres no reconocidos.")

    # Cada clase debe tener un único nombre.
    names = split_df[
        ["label_code_l2", "label_name_l2"]
    ].drop_duplicates()

    if names["label_code_l2"].duplicated().any():
        raise ValueError("Una clase de nivel 2 tiene más de un nombre.")

    project_support = pd.crosstab(
        split_df["label_code_l2"],
        split_df["split"],
    ).reindex(columns=split_names, fill_value=0)

    group_support = (
        split_df.groupby(["label_code_l2", "split"])["summary_group"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=split_names, fill_value=0)
    )

    report = pd.DataFrame(index=project_support.index)
    report["label_name_l2"] = names.set_index("label_code_l2")["label_name_l2"]

    for part in split_names:
        report[f"projects_{part}"] = project_support[part]
        report[f"groups_{part}"] = group_support[part]

    report["projects_total"] = project_support.sum(axis=1)
    report.index.name = "label_code_l2"

    return report.reset_index()


def main():
    config_path = Path("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    table_path = Path(config["paths"]["tables"]) / "group_support_by_split.csv"
    run_path = Path(config["paths"]["runs"]) / "group_support_manifest.json"

    existing = [str(path) for path in [table_path, run_path] if path.exists()]
    if existing:
        raise FileExistsError(
            "Ya existen resultados; no se ha sobrescrito ninguno: "
            + ", ".join(existing)
        )

    # load_splits comprueba la procedencia y la coherencia de la división.
    split_df = load_splits()
    report = calculate_group_support(split_df)

    if len(report) != split_df["label_code_l2"].nunique():
        raise ValueError("El informe no contiene todas las clases.")

    for part in ["train", "val", "test"]:
        if (report[f"groups_{part}"] == 0).any():
            raise ValueError(f"Hay alguna clase sin grupos en {part}.")

    split_hash, row_count = canonical_sha256("data/splits/assignments.csv")

    if row_count != len(split_df):
        raise ValueError("La asignación no coincide con la tabla cargada.")

    table_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.parent.mkdir(parents=True, exist_ok=True)

    report.to_csv(table_path, index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "soporte_agregado_por_clase_y_grupos",
        "project_count": len(split_df),
        "class_count_l2": len(report),
        "split_canonical_sha256": split_hash,
        "config_sha256": sha256_file(config_path),
        "code_sha256": {
            "src/group_support.py": sha256_file("src/group_support.py"),
            "src/load_splits.py": sha256_file("src/load_splits.py"),
        },
        "output_sha256": sha256_file(table_path),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "models_trained": 0,
        "predictive_test_metrics_calculated": False,
    }

    write_json(run_path, manifest)

    print("Tabla agregada:", table_path)
    print("Registro de ejecución:", run_path)
    print("Clases:", len(report))
    print(
        "Clases con un único grupo en test:",
        int((report["groups_test"] == 1).sum()),
    )
    print("Huella canónica de la partición:", split_hash)


if __name__ == "__main__":
    main()
