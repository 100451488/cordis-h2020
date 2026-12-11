"""Inferencia fija de T05/T06/T07, L1 y L2. No busca hiperparámetros.
Por defecto audita val; test requiere autorización explícita tras #27.
Los modelos ajustados y auditados en val son los mismos que predicen test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from src.baseline import majority_class
from src.tfidf_lr import N_THREADS, SEED, evaluate, joined, make_classifier, make_vectorizer
from src.word2vec_lr import MODEL_PATH, MODEL_INFO, W2V_PARAMS, doc_vectors, make_model, train_word2vec

SPLIT_SHA = "ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460"
SPECS = {
    "baseline_l1": ("baseline", 1, None, None, None),
    "baseline_l2": ("baseline", 2, None, None, None),
    "tfidf_lr_l1": ("tfidf", 1, 10.0, "balanced", "tfidf_lr_l1_run.json"),
    "tfidf_lr_l2": ("tfidf", 2, 10.0, "balanced", "tfidf_lr_run.json"),
    "w2v_lr_l1": ("w2v", 1, 0.1, None, "w2v_lr_l1_run.json"),
    "w2v_lr_l2": ("w2v", 2, 1.0, None, "w2v_lr_run.json"),
}
BASELINE_EXPECTED = {1: 0.0938, 2: 0.0050}
ROUND_TOL = 0.000050001


def ids(frame):
    values = frame["projectID"].astype("string")
    if values.isna().any() or values.str.strip().eq("").any() or values.duplicated().any():
        raise ValueError("projectID ausente, vacío o duplicado.")
    return values.astype(str).tolist()


def fit_fixed(train, tokens, selected, keyed_vectors=None, *, min_df=5, max_df=0.5):
    """Ajusta únicamente con train; devuelve transformadores y clasificadores."""
    train_ids = ids(train)
    families = {SPECS[k][0] for k in selected}
    vectorizer = None
    matrices = {}
    if "tfidf" in families:
        vectorizer = make_vectorizer((1, 2))
        vectorizer.set_params(min_df=min_df, max_df=max_df)
        matrices["tfidf"] = vectorizer.fit_transform(joined(tokens[p] for p in train_ids))
    if "w2v" in families:
        if keyed_vectors is None:
            raise ValueError("Falta Word2Vec ajustado exclusivamente en train.")
        matrices["w2v"], _ = doc_vectors([tokens[p] for p in train_ids], keyed_vectors)
    fitted = {}
    for key in selected:
        family, level, c, weight, _ = SPECS[key]
        y = train[f"label_code_l{level}"].astype(str).to_numpy()
        if family == "baseline":
            fitted[key] = majority_class(y)
        else:
            model = make_model(c, weight) if family == "w2v" else make_classifier(c, weight)
            with threadpool_limits(limits=N_THREADS):
                model.fit(matrices[family], y)
            fitted[key] = model
    return fitted, vectorizer, keyed_vectors


def predict_fixed(state, target, tokens):
    """Solo transforma y predice; no consulta etiquetas ni vuelve a ajustar."""
    fitted, vectorizer, keyed_vectors = state
    target_ids = ids(target)
    families = {SPECS[k][0] for k in fitted}
    matrices = {}
    if "tfidf" in families:
        matrices["tfidf"] = vectorizer.transform(joined(tokens[p] for p in target_ids))
    if "w2v" in families:
        matrices["w2v"], _ = doc_vectors([tokens[p] for p in target_ids], keyed_vectors)
    output = {}
    for key, model in fitted.items():
        family, level, _, _, _ = SPECS[key]
        with threadpool_limits(limits=N_THREADS):
            pred = [model] * len(target_ids) if family == "baseline" else model.predict(matrices[family])
        output[key] = pd.DataFrame({"projectID": target_ids, f"pred_label_code_l{level}": np.asarray(pred, dtype=str)})
    return output


def verify_reference(pred, path, level):
    col = f"pred_label_code_l{level}"
    ref = pd.read_csv(path, dtype="string", keep_default_na=False)
    if set(ids(ref)) != set(ids(pred)):
        raise ValueError(f"IDs diferentes en {path}")
    if ref[col].str.strip().eq("").any():
        raise ValueError(f"Predicción vacía en {path}")
    a = ref.set_index("projectID")[col]
    b = pred.set_index("projectID")[col].reindex(a.index)
    if not np.array_equal(a.astype(str).to_numpy(), b.astype(str).to_numpy()):
        raise ValueError(f"Predicciones diferentes de la referencia congelada: {path}")


def audit_metrics(key, val, pred, runs_dir):
    family, level, c, weight, filename = SPECS[key]
    truth = val.set_index(val["projectID"].astype(str))[f"label_code_l{level}"].astype(str)
    prediction = pred.set_index("projectID")[f"pred_label_code_l{level}"]
    if set(truth.index) != set(prediction.index) or prediction.index.has_duplicates:
        raise ValueError(f"IDs incorrectos en {key}")
    metrics = evaluate(truth.to_numpy(), prediction.reindex(truth.index).to_numpy())
    if family == "baseline":
        expected = {"macro_f1": BASELINE_EXPECTED[level]}
    else:
        manifest = json.loads((runs_dir / filename).read_text(encoding="utf-8"))
        best = manifest["best"]
        if float(best["C"]) != c or (None if best["class_weight"] in ("none", "None", None) else best["class_weight"]) != weight:
            raise ValueError(f"Configuración congelada distinta en {filename}")
        if family == "tfidf" and best["ngram_range"] != "1-2":
            raise ValueError(f"N-gramas distintos en {filename}")
        expected = manifest.get("common_validation_metrics") or {
            name: best[f"val_{name}"] for name in metrics if f"val_{name}" in best
        }
    if key == "tfidf_lr_l2" and (runs_dir / "extension_run.json").is_file():
        reference = json.loads(
            (runs_dir / "extension_run.json").read_text(encoding="utf-8")
        )["best_by_modality"]["text_only"]
        expected = {name: reference[name] for name in metrics}

    tolerance = 0.002 if key in {"w2v_lr_l2", "tfidf_lr_l1", "tfidf_lr_l2"} else ROUND_TOL

    for metric, value in expected.items():
        if metric in metrics and abs(float(metrics[metric]) - float(value)) > tolerance:
            raise RuntimeError(f"{key}: {metric} observado={metrics[metric]:.8f}, histórico={value}. No abrir test.")
    return {k: float(v) for k, v in metrics.items()}


def load_verified_w2v(train_tokens, signature):
    """Reutiliza la caché v2 solo si coincide; nunca sobrescribe la histórica."""
    import gensim
    token_hash = hashlib.sha256(json.dumps(train_tokens, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    info = {"params": W2V_PARAMS, "seed": SEED, "workers": 1,
            "gensim_version": gensim.__version__, "tokens_signature": signature,
            "n_train_docs": len(train_tokens), "train_tokens_sha256": token_hash}
    if MODEL_PATH.is_file() and MODEL_INFO.is_file():
        saved = json.loads(MODEL_INFO.read_text(encoding="utf-8"))
        if saved.get("info") == info:
            model = gensim.models.Word2Vec.load(str(MODEL_PATH))
            return model.wv, {**info, "source": "verified_cache", "model_sha256": file_sha(MODEL_PATH)}
    model = train_word2vec(train_tokens)
    return model.wv, {**info, "source": "retrained_fixed_train_only"}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("val", "test"), default="val")
    parser.add_argument("--models", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--confirm-frozen", action="store_true", help="Solo tras aprobación de #27.")
    parser.add_argument("--reference-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/predictions"))
    args = parser.parse_args()
    if args.partition == "test" and not args.confirm_frozen:
        parser.error("Test reservado: requiere acuerdo #27 y --confirm-frozen.")
    if len(set(args.models)) != len(args.models):
        parser.error("No repetir modelos.")
    from src.load_splits import load_splits
    from src.check_split_identity import canonical_sha256
    from src.preprocessing import build_or_load_tokens, tokenize_texts
    from src.model_provenance import build_provenance

    split = load_splits()
    digest, n = canonical_sha256("data/splits/assignments.csv")
    if digest != SPLIT_SHA or n != 31982:
        raise ValueError("No corresponde a la partición común congelada.")
    train_val = split.loc[split["split"].isin(["train", "val"])].copy()
    train = train_val.loc[train_val["split"].eq("train")]
    val = train_val.loc[train_val["split"].eq("val")]
    if (len(train), len(val)) != (22388, 4799):
        raise ValueError("Tamaños de train/val incorrectos.")
    args.output_dir = args.output_dir.resolve()
    out = args.output_dir / "classical_audit" if args.partition == "val" else args.output_dir
    paths = {k: out / f"{k}_{args.partition}.csv" for k in args.models}
    audit_path = out / ("audit_" + "_".join(sorted(args.models)) + f"_{args.partition}.json")
    if any(p.exists() for p in [*paths.values(), audit_path]):
        raise FileExistsError("Ya existe una salida; conservarla y usar un directorio nuevo.")
    families = {SPECS[k][0] for k in args.models}
    tokens, signature = {}, None
    if families - {"baseline"}:
        tokens, signature = build_or_load_tokens(train_val["projectID"].astype(str), train_val["summary"])
    runs_dir = Path("results/runs")
    provenance = {}
    for key in args.models:
        family, level, _, _, filename = SPECS[key]
        if filename:
            historic = json.loads((runs_dir / filename).read_text(encoding="utf-8"))
            current = build_provenance(train_val, tokens, level=level)
            provenance[key] = current
            if historic.get("provenance") and historic["provenance"] != current:
                raise RuntimeError(f"Procedencia distinta para {key}; revisar antes de test.")
            if family == "w2v":
                old_hash = historic.get("word2vec", {}).get("train_tokens_sha256")
                if old_hash:
                    actual = hashlib.sha256(json.dumps([tokens[p] for p in ids(train)], ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                    if actual != old_hash:
                        raise RuntimeError(f"Tokens de entrenamiento distintos en {key}.")
    wv, w2v_info = None, None
    if "w2v" in families:
        wv, w2v_info = load_verified_w2v([tokens[p] for p in ids(train)], signature)
    state = fit_fixed(train, tokens, args.models, wv)
    val_preds = predict_fixed(state, val, tokens)
    audits = {}
    reference_names = {"baseline_l2": "baseline_val.csv", "baseline_l1": "baseline_l1_val.csv",
                       "tfidf_lr_l2": "tfidf_lr_val.csv", "tfidf_lr_l1": "tfidf_lr_l1_val.csv",
                       "w2v_lr_l2": "w2v_lr_val.csv", "w2v_lr_l1": "w2v_lr_l1_val.csv"}
    for key, pred in val_preds.items():
        metrics = audit_metrics(key, val, pred, runs_dir)
        ref = args.reference_dir / reference_names[key]
        exact = ref.is_file()
        if exact:
            verify_reference(pred, ref, SPECS[key][1])
        audits[key] = {"metrics": metrics, "exact_reference_verified": exact,
                       "reference_sha256": file_sha(ref) if exact else None}
        print(f"[OK val] {key}: {metrics}; referencia exacta={exact}")
    preds = val_preds
    if args.partition == "test":
        test = split.loc[split["split"].eq("test"), ["projectID", "summary"]].copy()
        if len(test) != 4795:
            raise ValueError("Tamaño de test incorrecto.")
        if families - {"baseline"}:
            test_tokens = tokenize_texts(test["summary"].fillna("").astype(str).tolist())
            tokens = dict(zip(ids(test), test_tokens))
        preds = predict_fixed(state, test, tokens)
    out.mkdir(parents=True, exist_ok=True)
    for key, pred in preds.items():
        pred.to_csv(paths[key], index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    audit_path.write_text(json.dumps({
        "partition": args.partition, "test_used": args.partition == "test", "split_sha256": digest,
        "commit": commit, "seed": SEED, "specs": {k: SPECS[k] for k in args.models},
        "validation": audits, "provenance": provenance, "tokens_signature": signature, "word2vec": w2v_info,
        "prediction_sha256": {k: file_sha(p) for k, p in paths.items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Salidas privadas: {out}")


if __name__ == "__main__":
    main()
