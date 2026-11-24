"""Ejecuta la preparación y auditoría de la fase 1 desde config.json."""

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from src.data import load_data, build_taxonomy, prepare_projects


def sha256_file(path):
    """Calcula la huella de un archivo sin cargarlo entero en memoria."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, content):
    """Guarda JSON legible en UTF-8."""
    Path(path).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    config_path = Path("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    paths = {name: Path(value) for name, value in config["paths"].items()}

    # Este script implementa únicamente la regla principal acordada.
    if config["labels"]["rule"] != "first_valid_level2":
        raise ValueError("Este script requiere la regla first_valid_level2.")

    for name in ["processed", "tables", "runs"]:
        paths[name].mkdir(parents=True, exist_ok=True)

    print("1. Leyendo los Excel...")
    projects_df, scivoc_df = load_data(paths["projects"], paths["scivoc"])

    print("2. Comprobando la taxonomía...")
    code_to_path, l2_to_l1, taxonomy_issues_df = build_taxonomy(scivoc_df)

    print("3. Construyendo etiquetas...")
    prepared_df, exclusions_df, code_issues_df, comparison_df = prepare_projects(
        projects_df,
        code_to_path,
        label_rule=config["labels"]["rule"],
    )

    # Comprobaciones antes de guardar.
    if prepared_df["projectID"].duplicated().any():
        raise ValueError("Hay projectID duplicados en la tabla preparada.")

    for row in prepared_df.itertuples():
        if row.label_code_l2 not in row.all_label_codes_l2:
            raise ValueError(f"Etiqueta L2 ausente de alternativas: {row.projectID}")
        if row.label_code_l1 not in row.all_label_codes_l1:
            raise ValueError(f"Etiqueta L1 ausente de alternativas: {row.projectID}")
        if l2_to_l1[row.label_code_l2] != row.label_code_l1:
            raise ValueError(f"Raíz incoherente: {row.projectID}")

    print("4. Guardando tabla y auditorías locales...")

    # Orientación table conserva las listas como listas JSON.
    prepared_path = paths["processed"] / "prepared.json"
    prepared_df.to_json(
        prepared_path,
        orient="table",
        index=False,
        force_ascii=False,
        date_format="iso",
        double_precision=15,
    )

    exclusions_df.to_csv(paths["processed"] / "exclusions.csv", index=False)
    code_issues_df.to_csv(paths["processed"] / "code_issues.csv", index=False)
    taxonomy_issues_df.to_csv(paths["processed"] / "taxonomy_issues.csv", index=False)
    comparison_df.to_csv(
        paths["processed"] / "label_rule_comparison.csv",
        index=False,
    )

    write_json(paths["processed"] / "code_to_path.json", code_to_path)
    write_json(paths["processed"] / "hierarchy_l2_to_l1.json", l2_to_l1)

    # Los códigos son identificadores: el índice consecutivo se usará
    # más adelante como salida de los clasificadores.
    class_maps = {}

    for level in [1, 2]:
        code_col = f"label_code_l{level}"
        name_col = f"label_name_l{level}"

        pairs = prepared_df[[code_col, name_col]].drop_duplicates()
        if pairs[code_col].duplicated().any():
            raise ValueError(f"Un código L{level} tiene varios nombres.")

        pairs = pairs.sort_values(code_col, key=lambda col: col.map(int))
        codes = pairs[code_col].tolist()

        class_maps[f"level{level}"] = {
            "code_to_index": {code: i for i, code in enumerate(codes)},
            "index_to_code": codes,
            "code_to_name": dict(zip(pairs[code_col], pairs[name_col])),
        }

        distribution = (
            prepared_df.groupby([code_col, name_col])
            .size()
            .reset_index(name="count")
        )
        distribution["percent"] = 100 * distribution["count"] / len(prepared_df)
        distribution.to_csv(
            paths["tables"] / f"label_distribution_l{level}.csv",
            index=False,
        )

    write_json(paths["processed"] / "class_maps.json", class_maps)

    # Auditoría básica de columnas: tipos y valores ausentes.
    column_records = []
    for table_name, frame in [("projects", projects_df), ("scivoc", scivoc_df)]:
        for column in frame.columns:
            column_records.append({
                "table": table_name,
                "column": column,
                "dtype": str(frame[column].dtype),
                "missing": int(frame[column].isna().sum()),
            })

    pd.DataFrame(column_records).to_csv(
        paths["tables"] / "column_audit.csv",
        index=False,
    )

    summaries = prepared_df["summary"].fillna("").astype(str)
    word_counts = summaries.str.split().str.len()

    audit = {
        "projects_rows": len(projects_df),
        "scivoc_rows": len(scivoc_df),
        "taxonomy_missing_code": int(scivoc_df["code"].isna().sum()),
        "first_valid_level2_rows": int(
            comparison_df["first_valid_level2"].notna().sum()
        ),
        "first_code_only_rows": int(
            comparison_df["first_code_only"].notna().sum()
        ),
        "recovered_rows": int(comparison_df["recovered"].sum()),
        "excluded_rows": len(exclusions_df),
        "classes_l2": int(prepared_df["label_code_l2"].nunique()),
        "classes_l1": int(prepared_df["label_code_l1"].nunique()),
        "empty_summaries": int(summaries.str.strip().eq("").sum()),
        "short_summaries_at_most_3_words": int(word_counts.le(3).sum()),
        "extra_duplicate_summaries_strip": int(
            summaries.str.strip().duplicated().sum()
        ),
    }

    pd.DataFrame(
        [{"metric": key, "observed": value} for key, value in audit.items()]
    ).to_csv(paths["tables"] / "data_audit.csv", index=False)

    # El manifiesto deja constancia de las entradas y versiones utilizadas.
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": 1,
        "mode": config["mode"],
        "config": config,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "openpyxl": openpyxl.__version__,
        "input_sha256": {
            "projects.xlsx": sha256_file(paths["projects"]),
            "SciVocCodes.xlsx": sha256_file(paths["scivoc"]),
        },
        "code_sha256": {
            "src/data.py": sha256_file("src/data.py"),
            "src/phase1.py": sha256_file("src/phase1.py"),
            "src/load_prepared.py": sha256_file("src/load_prepared.py"),
        },
        "prepared_sha256": sha256_file(prepared_path),
        "output_sha256": {
            str(path): sha256_file(path)
            for path in [
                prepared_path,
                paths["processed"] / "exclusions.csv",
                paths["processed"] / "code_issues.csv",
                paths["processed"] / "taxonomy_issues.csv",
                paths["processed"] / "label_rule_comparison.csv",
                paths["processed"] / "code_to_path.json",
                paths["processed"] / "hierarchy_l2_to_l1.json",
                paths["processed"] / "class_maps.json",
                paths["tables"] / "column_audit.csv",
                paths["tables"] / "data_audit.csv",
                paths["tables"] / "label_distribution_l1.csv",
                paths["tables"] / "label_distribution_l2.csv",
            ]
        },
        "ordered_project_ids": prepared_df["projectID"].astype(str).tolist(),
        "split": None,
        "models_trained": 0,
    }

    write_json(paths["processed"] / "manifest.json", manifest)

    print("\nAUDITORÍA")
    for key, value in audit.items():
        print(f"{key}: {value}")

    print("\nArchivos guardados. Revisar incidencias antes de cerrar la fase 1.")


if __name__ == "__main__":
    main()
