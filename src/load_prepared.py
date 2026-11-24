"""Carga la tabla preparada tras comprobar su procedencia."""

import json
import platform
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from src.phase1 import sha256_file


def load_prepared(config_path="config.json"):
    """Comprueba el manifiesto y devuelve la tabla preparada.

    Si cambia una fuente, el código, la configuración o una versión
    registrada, se detiene y pide regenerar los artefactos.
    """
    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(f"No existe la configuración: {config_path}")

    # El script de preparación actual interpreta las rutas desde la carpeta
    # en la que se ejecuta. Debemos cargarlo desde la raíz del proyecto.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    processed = Path(config["paths"]["processed"])

    manifest_path = processed / "manifest.json"
    prepared_path = processed / "prepared.json"

    if not manifest_path.is_file() or not prepared_path.is_file():
        raise FileNotFoundError(
            "Faltan manifest.json o prepared.json. "
            "Ejecuta primero python -m src.phase1."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if config != manifest["config"]:
        raise ValueError("La configuración ha cambiado. Regenera la fase 1.")

    versions = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "openpyxl": openpyxl.__version__,
    }

    for name, current in versions.items():
        if current != manifest[name]:
            raise ValueError(
                f"La versión de {name} ha cambiado "
                f"({manifest[name]} -> {current}). Revisa y regenera."
            )

    inputs = {
        "projects.xlsx": Path(config["paths"]["projects"]),
        "SciVocCodes.xlsx": Path(config["paths"]["scivoc"]),
    }

    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Falta el archivo original: {path}")
        if sha256_file(path) != manifest["input_sha256"][name]:
            raise ValueError(f"Ha cambiado {name}. Regenera la fase 1.")

    for name, expected_hash in manifest["code_sha256"].items():
        path = Path(name)
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Ha cambiado {name}. Regenera la fase 1.")

    if "output_sha256" not in manifest:
        raise ValueError("Manifiesto antiguo. Regenera la fase 1.")

    for name, expected_hash in manifest["output_sha256"].items():
        path = Path(name)
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Ha cambiado el artefacto {name}. Regenera la fase 1.")

    if sha256_file(prepared_path) != manifest["prepared_sha256"]:
        raise ValueError("La tabla preparada ha cambiado. Regenera la fase 1.")

    prepared_df = pd.read_json(prepared_path, orient="table")

    if prepared_df["projectID"].astype(str).tolist() != manifest["ordered_project_ids"]:
        raise ValueError("Los IDs de la tabla no coinciden con el manifiesto.")

    return prepared_df


if __name__ == "__main__":
    prepared_df = load_prepared()
    print(f"Tabla verificada: {len(prepared_df)} proyectos.")
