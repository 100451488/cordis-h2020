"""Huellas comparables de datos y tokens para modelos de train/val."""

import argparse
import hashlib
import json
from pathlib import Path


def _digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, ensure_ascii=True,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_provenance(split_df, tokens):
    """Registra huellas por partición, sensibles al contenido y al orden.

    La huella canónica ordena por ID; la de orden conserva el orden real
    de entrenamiento. Incluyen ID, etiqueta L2, resumen y tokens. No
    se publican textos ni predicciones individuales.
    """
    if not split_df["split"].isin(["train", "val"]).all():
        raise ValueError("La procedencia debe contener solo train y val.")
    ids = split_df["projectID"].astype(str)
    if ids.duplicated().any() or set(ids) != set(tokens):
        raise ValueError("Los IDs de datos y tokens deben coincidir sin duplicados.")
    result = {"schema": 1}
    for split in ("train", "val"):
        frame = split_df.loc[split_df["split"].eq(split)]
        rows = [
            [str(pid), str(label), str(summary), tokens[str(pid)]]
            for pid, label, summary in frame[
                ["projectID", "label_code_l2", "summary"]
            ].itertuples(index=False, name=None)
        ]
        if not rows:
            raise ValueError(f"Partición vacía: {split}")
        result[split] = {
            "n_projects": len(rows),
            "canonical_sha256": _digest(sorted(rows, key=lambda row: row[0])),
            "ordered_sha256": _digest(rows),
        }
    return result


def compare_provenance(first, second):
    """Rechaza manifiestos antiguos o procedencias no equivalentes."""
    a, b = first.get("provenance"), second.get("provenance")
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise ValueError("Falta procedencia: regenerar ambos manifiestos.")
    if a.get("schema") != 1 or b.get("schema") != 1:
        raise ValueError("Esquema de procedencia incompatible.")
    for split in ("train", "val"):
        for key in ("n_projects", "canonical_sha256", "ordered_sha256"):
            left = a.get(split, {}).get(key)
            right = b.get(split, {}).get(key)
            if left is None or right is None or left != right:
                raise ValueError(f"Procedencia distinta o incompleta: {split}/{key}.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    first = json.loads(Path(args.first).read_text(encoding="utf-8"))
    second = json.loads(Path(args.second).read_text(encoding="utf-8"))
    compare_provenance(first, second)
    print("Procedencia train/val coincidente (contenido y orden).")


if __name__ == "__main__":
    main()
