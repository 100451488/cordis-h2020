"""Calcula la huella canónica de una partición previamente validada."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


COLUMNS = [
    "projectID",
    "summary_group",
    "split",
    "label_code_l1",
    "label_code_l2",
]


def canonical_sha256(assignment_path):
    """Calcula una huella independiente del orden y de los saltos de línea."""
    with Path(assignment_path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != COLUMNS:
            raise ValueError("Las columnas de la asignación no son las esperadas.")

        rows = [[row[column] for column in COLUMNS] for row in reader]

    ids = [row[0] for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Hay projectID duplicados.")

    rows.sort(key=lambda row: int(row[0]))

    canonical = json.dumps(
        rows,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest(), len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected",
        help="Huella esperada; si se proporciona, debe coincidir.",
    )
    args = parser.parse_args()

    # Primero verificamos manifiesto, entradas, código y asignación.
    from src.load_splits import load_splits

    split_df = load_splits()

    digest, row_count = canonical_sha256("data/splits/assignments.csv")

    if row_count != len(split_df):
        raise ValueError("El número de filas no coincide con la partición validada.")

    print("Proyectos:", row_count)
    print("SHA-256 canónico:", digest)

    if args.expected:
        if digest != args.expected.lower():
            raise ValueError("La huella no coincide con la esperada.")
        print("La huella coincide con la esperada.")


if __name__ == "__main__":
    main()
