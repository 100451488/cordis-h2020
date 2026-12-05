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


def _fingerprints(rows):
    return {
        "canonical_sha256": _digest(sorted(rows, key=lambda row: row[0])),
        "ordered_sha256": _digest(rows),
    }


def build_provenance(split_df, tokens, *, level=2):
    """Registra por separado el corpus y las etiquetas utilizadas por el modelo."""
    if level not in (1, 2):
        raise ValueError("El nivel de etiquetas debe ser 1 o 2.")
    target = f"label_code_l{level}"
    if target not in split_df or split_df[target].isna().any():
        raise ValueError(f"Faltan etiquetas para {target}.")
    if not split_df["split"].isin(["train", "val"]).all():
        raise ValueError("La procedencia debe contener solo train y val.")
    ids = split_df["projectID"].astype(str)
    if ids.duplicated().any() or set(ids) != set(tokens):
        raise ValueError("Los IDs de datos y tokens deben coincidir sin duplicados.")
    result = {"schema": 2, "label_level": level}
    for split in ("train", "val"):
        frame = split_df.loc[split_df["split"].eq(split)]
        if frame.empty:
            raise ValueError(f"Partición vacía: {split}")
        corpus, targets = [], []
        for pid, summary, label in frame[
            ["projectID", "summary", target]
        ].itertuples(index=False, name=None):
            pid = str(pid)
            corpus.append([pid, str(summary), tokens[pid]])
            targets.append([pid, level, str(label)])
        result[split] = {
            "n_projects": len(frame),
            "corpus": _fingerprints(corpus),
            "target": _fingerprints(targets),
        }
    return result


def compare_provenance(first, second, *, corpus_only=False):
    """Compara corpus y objetivo, o solo el corpus si se solicita."""
    a, b = first.get("provenance"), second.get("provenance")
    for record in (a, b):
        if not isinstance(record, dict) or record.get("schema") != 2:
            raise ValueError("Se necesita procedencia de esquema 2: regenerar el manifiesto.")
        if record.get("label_level") not in (1, 2):
            raise ValueError("Falta un nivel de etiquetas válido.")
    if not corpus_only and a["label_level"] != b["label_level"]:
        raise ValueError("Niveles diferentes. Para comparar el corpus usa --corpus-only.")
    sections = ("corpus",) if corpus_only else ("corpus", "target")
    for split in ("train", "val"):
        left, right = a.get(split), b.get(split)
        if not isinstance(left, dict) or not isinstance(right, dict):
            raise ValueError(f"Falta procedencia de {split}.")
        if not left.get("n_projects") or left["n_projects"] != right.get("n_projects"):
            raise ValueError(f"Número de proyectos distinto o ausente en {split}.")
        for section in sections:
            x, y = left.get(section), right.get(section)
            if not isinstance(x, dict) or not isinstance(y, dict):
                raise ValueError(f"Falta procedencia de {split}/{section}.")
            for key in ("canonical_sha256", "ordered_sha256"):
                if not x.get(key) or x[key] != y.get(key):
                    raise ValueError(f"Procedencia distinta o incompleta: {split}/{section}/{key}.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--corpus-only", action="store_true",
                        help="Compara IDs, resúmenes, tokens y orden entre niveles.")
    args = parser.parse_args()
    first = json.loads(Path(args.first).read_text(encoding="utf-8"))
    second = json.loads(Path(args.second).read_text(encoding="utf-8"))
    compare_provenance(first, second, corpus_only=args.corpus_only)
    scope = "Corpus" if args.corpus_only else "Corpus y etiquetas"
    print(f"{scope}: coincidencia en train y val (contenido y orden).")


if __name__ == "__main__":
    main()
