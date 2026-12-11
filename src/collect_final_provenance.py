"""Reunir procedencia declarada por productores, sin evaluar etiquetas.

No calcula hashes nuevos como sustituto de la evidencia de origen: verifica
los hashes declarados contra los archivos recibidos. Solo después de #27.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.run_final_test_evaluation import FINAL_TEST_MODELS, SPLIT_SHA, validate_provenance


def classical_fragment(audit):
    """Adaptar el manifiesto privado que ya genera infer_classical_test."""
    if audit.get("partition") != "test" or audit.get("test_used") is not True:
        raise ValueError("Se necesita un manifiesto de inferencia clásica de test autorizado.")
    if audit.get("split_sha256") != SPLIT_SHA:
        raise ValueError("Huella clásica incompatible.")
    expected = {"baseline_l1", "baseline_l2", "tfidf_lr_l1", "tfidf_lr_l2", "w2v_lr_l1", "w2v_lr_l2"}
    hashes = audit["prediction_sha256"]
    if not hashes or not set(hashes).issubset(expected):
        raise ValueError("Claves clásicas incorrectas.")
    if set(hashes) != set(audit["validation"]):
        raise ValueError("Falta auditoría de validación de algún modelo clásico.")
    result = {}
    for key, digest in hashes.items():
        validation = audit["validation"][key]
        if not validation.get("metrics"):
            raise ValueError(f"Faltan métricas de auditoría de val de {key}.")
        item = {"inference_commit": audit["commit"], "prediction_sha256": digest}
        if validation.get("reference_sha256"):
            if validation.get("exact_reference_verified") is not True:
                raise ValueError(f"Referencia de val no comprobada de {key}.")
            item["validation_reference_sha256"] = validation["reference_sha256"]
        result[key] = item
    return result


def collect_records(fragments, paths):
    """Un productor por modelo; cobertura completa y verificación de hashes."""
    result = {}
    for fragment in fragments:
        if not isinstance(fragment, dict):
            raise ValueError("Cada fragmento debe ser un objeto JSON.")
        duplicates = set(result).intersection(fragment)
        if duplicates:
            raise ValueError(f"Productores duplicados: {sorted(duplicates)}")
        result.update(fragment)
    missing = set(paths) - set(result)
    extra = set(result) - set(paths)
    if missing or extra:
        raise ValueError(f"Procedencia incompleta: faltan={sorted(missing)}, sobran={sorted(extra)}")
    return validate_provenance(result, paths)


def prediction_paths(directory):
    return {s["model_key"]: Path(directory) / s["filename"] for s in FINAL_TEST_MODELS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--classical-audit", type=Path, action="append", default=[])
    parser.add_argument("--fragment", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("results/predictions/final_provenance.json"))
    parser.add_argument("--confirm-frozen", action="store_true")
    args = parser.parse_args()
    if not args.confirm_frozen:
        parser.error("Solo tras cerrar #27 y recibir las predicciones autorizadas.")
    if args.output.exists():
        raise FileExistsError(f"No sobrescribir {args.output}")
    fragments = [classical_fragment(json.loads(p.read_text(encoding="utf-8"))) for p in args.classical_audit]
    fragments += [json.loads(p.read_text(encoding="utf-8")) for p in args.fragment]
    records = collect_records(fragments, prediction_paths(args.predictions_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Procedencia verificada: {len(records)} modelos. {args.output}")


if __name__ == "__main__":
    main()
