"""Carga y valida la partición común antes de utilizarla."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.load_prepared import load_prepared
from src.phase1 import sha256_file
from src.splits import validate_split


def load_splits():
    """Devuelve los proyectos con su grupo y partición, tras verificarlos.

    Debe ejecutarse desde la raíz del proyecto.
    """
    config_path = Path("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    manifest_path = Path("data/splits/manifest.json")
    assignment_path = Path("data/splits/assignments.csv")

    if not manifest_path.is_file() or not assignment_path.is_file():
        raise FileNotFoundError(
            "Falta la partición o su manifiesto. "
            "Ejecuta primero python -m src.create_splits."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if sha256_file(config_path) != manifest["config_sha256"]:
        raise ValueError("La configuración de la partición ha cambiado.")

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }

    if versions != manifest["versions"]:
        raise ValueError(
            "Las versiones no coinciden con las registradas en la partición."
        )

    for name, expected_hash in manifest["code_sha256"].items():
        path = Path(name.replace("\\", "/"))
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"El código de particiones ha cambiado: {name}")

    for name, expected_hash in manifest["output_sha256"].items():
        # Aceptar separadores de ruta registrados en Windows o Linux.
        path = Path(name.replace("\\", "/"))
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"El artefacto de particiones ha cambiado: {name}")

    prepared_df = load_prepared()

    prepared_manifest_path = Path(config["paths"]["processed"]) / "manifest.json"
    prepared_manifest = json.loads(
        prepared_manifest_path.read_text(encoding="utf-8")
    )

    if prepared_manifest["prepared_sha256"] != manifest["prepared_sha256"]:
        raise ValueError(
            "La tabla preparada no coincide con la utilizada para dividir."
        )

    columns = [
        "projectID",
        "summary_group",
        "split",
        "label_code_l1",
        "label_code_l2",
    ]

    assignment = pd.read_csv(
        assignment_path,
        dtype={column: "string" for column in columns},
    )

    if assignment.columns.tolist() != columns:
        raise ValueError("Las columnas de la asignación no son las esperadas.")

    if assignment.isna().any().any():
        raise ValueError("Hay valores ausentes en la asignación.")

    if assignment["projectID"].duplicated().any():
        raise ValueError("Hay projectID repetidos en la asignación.")

    # La unión se hace con una clave auxiliar; projectID original se conserva.
    projects = prepared_df.copy()
    projects["_join_id"] = projects["projectID"].astype(str)

    assignment = assignment.rename(columns={
        "projectID": "_join_id",
        "label_code_l1": "_saved_label_l1",
        "label_code_l2": "_saved_label_l2",
    })

    combined = projects.merge(
        assignment,
        on="_join_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    if not combined["_merge"].eq("both").all():
        raise ValueError("Los IDs de la asignación y los datos no coinciden.")

    for level in [1, 2]:
        original = combined[f"label_code_l{level}"].astype(str)
        saved = combined[f"_saved_label_l{level}"].astype(str)

        if not original.equals(saved):
            raise ValueError(f"Las etiquetas guardadas de nivel {level} no coinciden.")

    combined = combined.drop(columns=[
        "_join_id",
        "_merge",
        "_saved_label_l1",
        "_saved_label_l2",
    ])

    support_df = validate_split(prepared_df, combined)

    if len(support_df) != prepared_df["label_code_l2"].nunique():
        raise ValueError("La tabla de soporte no contiene todas las clases.")

    return combined


if __name__ == "__main__":
    split_df = load_splits()
    print(f"Partición verificada: {len(split_df)} proyectos.")
    print(split_df["split"].value_counts().to_string())
