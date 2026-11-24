"""Genera y guarda la partición común validada de CORDIS."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.load_prepared import load_prepared
from src.phase1 import sha256_file, write_json
from src.splits import (
    make_initial_split,
    repair_duplicate_groups,
    validate_split,
)


def main():
    config_path = Path("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # Esta implementación corresponde a las proporciones fijadas en la guía.
    planned = config["planned_not_implemented"]["split"]
    expected_proportions = {"train": 0.70, "val": 0.15, "test": 0.15}

    for name, expected in expected_proportions.items():
        if planned[name] != expected:
            raise ValueError(
                "La configuración de proporciones no coincide con el método "
                "implementado. Revisar el código antes de continuar."
            )

    seed = config["seed"]
    split_dir = Path("data/splits")
    tables_dir = Path(config["paths"]["tables"])

    assignment_path = split_dir / "assignments.csv"
    changes_path = split_dir / "repaired_groups.csv"
    ambiguous_path = split_dir / "ambiguous_groups.csv"
    support_path = tables_dir / "class_support_by_split.csv"
    manifest_path = split_dir / "manifest.json"

    outputs = [
        assignment_path,
        changes_path,
        ambiguous_path,
        support_path,
        manifest_path,
    ]

    existing = [
        str(path) for path in outputs
        if path != support_path and path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Ya existen salidas de partición; no se ha sobrescrito ninguna: "
            + ", ".join(existing)
        )

    print("1. Verificando los datos preparados...")
    prepared_df = load_prepared()

    print("2. Construyendo y reparando la división...")
    initial_df = make_initial_split(prepared_df, seed=seed)
    split_df, changes_df = repair_duplicate_groups(initial_df)

    print("3. Validando IDs, grupos, etiquetas y clases...")
    support_df = validate_split(prepared_df, split_df)

    # Añadir el nombre de cada clase a la tabla agregada de soporte.
    names = prepared_df[
        ["label_code_l2", "label_name_l2"]
    ].drop_duplicates()

    if names["label_code_l2"].duplicated().any():
        raise ValueError("Hay un código de nivel 2 asociado a varios nombres.")

    support_df = support_df.merge(
        names,
        on="label_code_l2",
        how="left",
        validate="one_to_one",
    )

    support_df = support_df[
        ["label_code_l2", "label_name_l2", "train", "val", "test"]
    ].copy()
    support_df["total"] = support_df[["train", "val", "test"]].sum(axis=1)

    # Registrar los grupos con varias etiquetas sin publicar sus textos.
    ambiguous_rows = []

    for group_hash, group in split_df.groupby("summary_group", sort=True):
        labels = sorted(group["label_code_l2"].astype(str).unique(), key=int)

        if len(labels) > 1:
            ambiguous_rows.append({
                "summary_group": group_hash,
                "group_size": len(group),
                "label_codes_l2": json.dumps(labels, ensure_ascii=False),
            })

    ambiguous_df = pd.DataFrame(
        ambiguous_rows,
        columns=["summary_group", "group_size", "label_codes_l2"],
    )

    # Guardamos únicamente los campos necesarios para reconstruir la división.
    assignments = split_df[
        [
            "projectID",
            "summary_group",
            "split",
            "label_code_l1",
            "label_code_l2",
        ]
    ].copy()

    # En un clon, la tabla agregada puede venir del repositorio.
    # Si existe, comprobamos su contenido antes de escribir salidas.
    if support_path.exists():
        existing_support = pd.read_csv(
            support_path,
            dtype={"label_code_l2": "string", "label_name_l2": "string"},
        )

        if existing_support.columns.tolist() != support_df.columns.tolist():
            raise ValueError("La tabla de soporte existente tiene otras columnas.")

        expected_support = support_df.copy()
        for column in ["label_code_l2", "label_name_l2"]:
            existing_support[column] = existing_support[column].astype("string")
            expected_support[column] = expected_support[column].astype("string")

        existing_support = existing_support.sort_values("label_code_l2").reset_index(drop=True)
        expected_support = expected_support.sort_values("label_code_l2").reset_index(drop=True)

        try:
            pd.testing.assert_frame_equal(
                existing_support, expected_support,
                check_dtype=False, check_exact=True,
            )
        except AssertionError as exc:
            raise ValueError(
                "La tabla de soporte existente no coincide. "
                "No se ha sobrescrito; revisar antes de continuar."
            ) from exc

    split_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    assignments.to_csv(assignment_path, index=False)
    changes_df.to_csv(changes_path, index=False)
    ambiguous_df.to_csv(ambiguous_path, index=False)
    if not support_path.exists():
        support_df.to_csv(support_path, index=False)

    sizes = (
        split_df["split"]
        .value_counts()
        .reindex(["train", "val", "test"])
    )

    prepared_manifest = json.loads(
        (
            Path(config["paths"]["processed"]) / "manifest.json"
        ).read_text(encoding="utf-8")
    )

    # Guardamos las huellas solo después de escribir y validar los archivos.
    manifest = {
        "phase": 2,
        "status": "provisional_pendiente_segunda_ejecucion_y_revision",
        "seed": seed,
        "label_version": config["labels"]["version"],
        "method": (
            "Estratificación inicial por filas en nivel 2; reparación "
            "determinista de grupos de resúmenes repetidos."
        ),
        "group_normalization": "Unir con un espacio los elementos de summary.split().",
        "target_proportions": expected_proportions,
        "sizes": {name: int(sizes[name]) for name in ["train", "val", "test"]},
        "repaired_groups": len(changes_df),
        "ambiguous_groups": len(ambiguous_df),
        "input_sha256": prepared_manifest["input_sha256"],
        "prepared_sha256": prepared_manifest["prepared_sha256"],
        "config_sha256": sha256_file(config_path),
        "code_sha256": {
            "src/data.py": sha256_file("src/data.py"),
            "src/phase1.py": sha256_file("src/phase1.py"),
            "src/load_prepared.py": sha256_file("src/load_prepared.py"),
            "src/splits.py": sha256_file("src/splits.py"),
            "src/create_splits.py": sha256_file("src/create_splits.py"),
        },
        "output_sha256": {
            str(path): sha256_file(path)
            for path in [assignment_path, changes_path, ambiguous_path, support_path]
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "models_trained": 0,
    }

    write_json(manifest_path, manifest)

    print("\nAsignación guardada localmente:", assignment_path)
    print("Manifiesto:", manifest_path)
    print("Soporte agregado por clase:", support_path)
    print("Tamaños:", manifest["sizes"])
    print("Grupos reparados:", len(changes_df))
    print("Grupos con etiquetas distintas:", len(ambiguous_df))
    print(
        "\nEstado provisional: falta reproducir la asignación "
        "en un segundo proceso y revisarla."
    )


if __name__ == "__main__":
    main()
