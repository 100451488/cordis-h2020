"""Inferencia reproducible desde checkpoints guardados para las tres MLP en L2 (39 clases).

Modelos congelados de Héctor (Fase 5 · T09a, T09b, T09c):
1. mlp_tfidf   : RegularizedTextMLP sobre TF-IDF (1,2) de summary lematizado (val Macro-F1 = 0.3947).
2. mlp_w2v     : TabularMLP sobre Word2Vec oficial de 200d sin normalizar (`raw`, val Macro-F1 = 0.3657).
3. mlp_context : TabularMLP sobre DistilBERT 768d congelado estandarizado (`std`, val Macro-F1 = 0.3463).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler, normalize
import torch
from torch import nn

from src.infer_finetuning_test import (
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    build_predictions_frame,
    load_canonical_index_to_code,
    verify_exact_reference,
)
from src.models import TabularMLP

try:
    from src.models import RegularizedTextMLP
except ImportError:
    class RegularizedTextMLP(nn.Module):
        """Respaldo equivalente si la PR #26 aún no se ha integrado en main."""

        def __init__(
            self,
            input_dim: int,
            num_classes: int = 39,
            hidden_dim: int = 256,
            dropout: float = 0.55,
        ) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


MLP_MODELS = ("mlp_tfidf", "mlp_w2v", "mlp_context")
TEST_TOKENS_CACHE = Path("artifacts/tokens/summary_tokens_test_spacy.json")


def load_or_tokenize_test_split(
    test_df: pd.DataFrame, *, n_process: int = 1, verbose: bool = True
) -> dict[str, list[str]]:
    """Tokeniza los resúmenes de test en una caché separada sin alterar train+val."""
    import spacy
    from src.preprocessing import (
        MIN_TOKEN_LENGTH,
        SPACY_MODEL,
        _ids_fingerprint,
        load_nlp,
        tokenize_texts,
    )

    test_ids = test_df["projectID"].astype(str).tolist()
    test_summaries = test_df["summary"].fillna("").astype(str).tolist()

    nlp = load_nlp()
    signature = {
        "input_sha256": _ids_fingerprint(test_ids, test_summaries),
        "spacy_version": spacy.__version__,
        "model": SPACY_MODEL,
        "model_version": nlp.meta.get("version"),
        "min_token_length": MIN_TOKEN_LENGTH,
        "rules": "lemma_lower, is_alpha, not is_stop, len>=3",
    }

    if TEST_TOKENS_CACHE.is_file():
        cached = json.loads(TEST_TOKENS_CACHE.read_text(encoding="utf-8"))
        if cached.get("signature") == signature:
            if verbose:
                print(f"Tokens de test leídos de la caché: {TEST_TOKENS_CACHE}")
            return cached["tokens"]

    if verbose:
        print(f"Lematizando {len(test_summaries)} resúmenes de test con spaCy...")
    t0 = time.perf_counter()
    token_lists = tokenize_texts(test_summaries, nlp=nlp, n_process=n_process)
    elapsed = time.perf_counter() - t0
    tokens = dict(zip(test_ids, token_lists))

    TEST_TOKENS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    TEST_TOKENS_CACHE.write_text(
        json.dumps({"signature": signature, "seconds": round(elapsed, 1), "tokens": tokens}),
        encoding="utf-8",
    )
    if verbose:
        print(f"Tokens de test guardados en {TEST_TOKENS_CACHE} ({elapsed:.1f} s).")
    return tokens


def load_mlp_checkpoint(
    checkpoint_path: Path, device: torch.device | str | None = None
) -> nn.Module:
    """Reconstruye RegularizedTextMLP o TabularMLP a partir de los tensores del checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint MLP: {checkpoint_path}")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    state_dict = (
        payload["model_state_dict"]
        if isinstance(payload, dict) and "model_state_dict" in payload
        else payload
    )

    if "net.1.weight" in state_dict and "net.1.running_mean" not in state_dict:
        hidden_dim, input_dim = state_dict["net.1.weight"].shape
        num_classes = state_dict["net.5.weight"].shape[0]
        model: nn.Module = RegularizedTextMLP(
            input_dim=int(input_dim),
            num_classes=int(num_classes),
            hidden_dim=int(hidden_dim),
            dropout=0.5,
        )
    elif "net.0.weight" in state_dict:
        linear_indices = sorted(
            int(k.split(".")[1])
            for k, tensor in state_dict.items()
            if k.startswith("net.") and k.endswith(".weight") and getattr(tensor, "ndim", 0) == 2
        )
        if len(linear_indices) < 2:
            raise ValueError(f"Estructura TabularMLP no reconocida en {checkpoint_path}")
        input_dim = int(state_dict[f"net.{linear_indices[0]}.weight"].shape[1])
        hidden_dims = tuple(
            int(state_dict[f"net.{idx}.weight"].shape[0]) for idx in linear_indices[:-1]
        )
        num_classes = int(state_dict[f"net.{linear_indices[-1]}.weight"].shape[0])
        model = TabularMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=0.3,
        )
    else:
        raise ValueError(f"Claves de state_dict no soportadas en {checkpoint_path}")

    model.load_state_dict(state_dict)
    model.to(dev)
    model.eval()
    return model


def predict_mlp_indices(
    model: nn.Module,
    X: np.ndarray | sp.spmatrix,
    *,
    batch_size: int = 256,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Ejecuta inferencia determinista por lotes sobre matrices dispersas o densas."""
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    n_samples = X.shape[0]
    preds: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch = X[start : min(start + batch_size, n_samples)]
            if sp.issparse(batch):
                batch = batch.toarray()
            xb = torch.as_tensor(batch, dtype=torch.float32, device=dev)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())

    return np.concatenate(preds, axis=0)


def apply_dense_norm(
    X_train: np.ndarray, X_eval: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica la normalización congelada ajustando parámetros solo con `train`."""
    if mode == "raw":
        return X_train.astype(np.float32, copy=False), X_eval.astype(np.float32, copy=False)
    if mode == "std":
        scaler = StandardScaler()
        return (
            scaler.fit_transform(X_train).astype(np.float32),
            scaler.transform(X_eval).astype(np.float32),
        )
    if mode == "l2":
        return (
            normalize(X_train, norm="l2").astype(np.float32),
            normalize(X_eval, norm="l2").astype(np.float32),
        )
    raise ValueError(f"Modo de normalización desconocido: {mode}")


def extract_distilbert_masked_mean(
    texts: list[str],
    *,
    model_name: str = MODEL_NAME,
    revision: str = MODEL_REVISION,
    max_length: int = MAX_LENGTH,
    batch_size: int = 64,
) -> np.ndarray:
    """Extrae embeddings 768d de DistilBERT congelado con masked mean pooling sin tokens especiales."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    encoder = AutoModel.from_pretrained(model_name, revision=revision).to(device)
    encoder.eval()

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    chunks: list[np.ndarray] = []
    cleaned = ["" if t is None else str(t) for t in texts]
    with torch.no_grad():
        for start in range(0, len(cleaned), batch_size):
            batch_texts = cleaned[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            is_special = torch.zeros_like(input_ids, dtype=torch.bool)
            for special_id in (cls_id, sep_id, pad_id):
                if special_id is not None:
                    is_special |= input_ids == special_id

            valid_mask = (attention_mask > 0) & (~is_special)
            valid_f = valid_mask.to(torch.float32).unsqueeze(-1)
            denom = valid_f.sum(dim=1).clamp(min=1.0)

            hidden = encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = (hidden * valid_f).sum(dim=1) / denom
            chunks.append(pooled.cpu().numpy().astype(np.float32))

    return np.vstack(chunks)


def build_features_for_partition(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    need_test_tokens: bool,
    norm_mode: str,
    embeddings_npz: Path | None = None,
    target_partition_name: str = "val",
) -> np.ndarray:
    """Construye la matriz de entrada de `target_df` ajustando transformadores solo en `train_df`."""
    if model_key in ("mlp_tfidf", "mlp_w2v"):
        from src.preprocessing import build_or_load_tokens

        train_val_df = pd.concat([train_df, val_df], ignore_index=True)
        tokens, token_signature = build_or_load_tokens(
            train_val_df["projectID"].astype(str), train_val_df["summary"]
        )
        if need_test_tokens:
            tokens = {**tokens, **load_or_tokenize_test_split(target_df)}

        train_ids = train_df["projectID"].astype(str).tolist()
        target_ids = target_df["projectID"].astype(str).tolist()

        if model_key == "mlp_tfidf":
            from src.tfidf_lr import joined, make_vectorizer

            vec = make_vectorizer((1, 2))
            vec.fit(joined(tokens[pid] for pid in train_ids))
            return vec.transform(joined(tokens[pid] for pid in target_ids))

        from src.word2vec_lr import doc_vectors, load_or_train

        train_token_lists = [tokens[pid] for pid in train_ids]
        target_token_lists = [tokens[pid] for pid in target_ids]
        w2v_model, _, _ = load_or_train(train_token_lists, token_signature, verbose=True)
        X_train, _ = doc_vectors(train_token_lists, w2v_model.wv)
        X_target, _ = doc_vectors(target_token_lists, w2v_model.wv)
        _, X_target_norm = apply_dense_norm(X_train, X_target, norm_mode)
        return X_target_norm

    if model_key == "mlp_context":
        if embeddings_npz is not None:
            data = np.load(embeddings_npz)
            X_train = data["X_train"]
            eval_key = f"X_{target_partition_name}"
            if eval_key not in data:
                raise KeyError(f"El archivo {embeddings_npz} no contiene la clave '{eval_key}'.")
            X_target = data[eval_key]
        else:
            X_train = extract_distilbert_masked_mean(
                train_df["summary"].fillna("").astype(str).tolist()
            )
            X_target = extract_distilbert_masked_mean(
                target_df["summary"].fillna("").astype(str).tolist()
            )
        _, X_target_norm = apply_dense_norm(X_train, X_target, norm_mode)
        return X_target_norm

    raise ValueError(f"Modelo MLP desconocido: {model_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MLP_MODELS, required=True, help="Modelo MLP congelado.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Ruta al archivo .pt.")
    parser.add_argument(
        "--partition",
        choices=("val", "test"),
        default="val",
        help="Partición objetivo (`val` por defecto; `test` solo tras cerrar la selección).",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--reference-val-csv",
        type=Path,
        default=None,
        help="CSV de validación congelado para auditar coincidencia exacta 4.799/4.799 antes de test.",
    )
    parser.add_argument(
        "--norm",
        choices=("auto", "raw", "std", "l2"),
        default="auto",
        help="Normalización de entrada (`auto` usa `raw` para mlp_w2v y `std` para mlp_context).",
    )
    parser.add_argument(
        "--embeddings-npz",
        type=Path,
        default=None,
        help="Opcional para mlp_context: archivo .npz con X_train y X_val / X_test ya extraídos.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--confirm-frozen", action="store_true", help="Confirmaci?n expl?cita tras cerrar #27.")
    parser.add_argument("--decision-commit", default=None, help="SHA de 40 caracteres del acuerdo aprobado.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.partition == "test":
        if args.reference_val_csv is None:
            parser.error("--partition test requiere --reference-val-csv para auditar validaci?n antes de test.")
        if not args.confirm_frozen or not args.decision_commit or not re.fullmatch(r"[0-9a-f]{40}", args.decision_commit):
            parser.error("--partition test requiere --confirm-frozen y SHA completo en --decision-commit.")
        subprocess.run(["git", "merge-base", "--is-ancestor", args.decision_commit, "HEAD"], check=True)

    out_path = args.output or Path(f"results/predictions/{args.model}_{args.partition}.csv")
    if out_path.exists() and not args.force:
        raise FileExistsError(f"Ya existe {out_path}. Usa --force para sobrescribir.")

    norm_mode = args.norm
    if norm_mode == "auto":
        norm_mode = "std" if args.model == "mlp_context" else "raw"

    from src.load_splits import load_splits

    split_df = load_splits()
    idx_to_code = load_canonical_index_to_code(level=2)
    train_df = split_df.loc[split_df["split"].eq("train")].reset_index(drop=True)
    val_df = split_df.loc[split_df["split"].eq("val")].reset_index(drop=True)

    model = load_mlp_checkpoint(args.checkpoint)

    if args.reference_val_csv is not None:
        print(f"Auditando checkpoint {args.checkpoint.name} ({args.model}) en validación...")
        X_val = build_features_for_partition(
            args.model,
            train_df,
            val_df,
            val_df,
            need_test_tokens=False,
            norm_mode=norm_mode,
            embeddings_npz=args.embeddings_npz,
            target_partition_name="val",
        )
        val_indices = predict_mlp_indices(model, X_val, batch_size=args.batch_size)
        val_pred_df = build_predictions_frame(val_df["projectID"], val_indices, idx_to_code, level=2)
        n_exact, total = verify_exact_reference(val_pred_df, args.reference_val_csv, level=2)
        print(f"[Auditoría val {args.model}] Coincidencia exacta: {n_exact}/{total}")
        if n_exact != total:
            raise RuntimeError(
                f"El checkpoint {args.checkpoint} no reproduce exactamente {args.reference_val_csv} ({n_exact}/{total})."
            )
        if args.partition == "val":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            val_pred_df.to_csv(out_path, index=False)
            print(f"Guardado: {out_path}")
            return

    target_df = split_df.loc[split_df["split"].eq(args.partition), ["projectID", "summary"]].reset_index(drop=True)
    print(f"Generando predicciones de {args.model} sobre `{args.partition}` ({len(target_df)} proyectos)...")
    X_target = build_features_for_partition(
        args.model,
        train_df,
        val_df,
        target_df,
        need_test_tokens=(args.partition == "test"),
        norm_mode=norm_mode,
        embeddings_npz=args.embeddings_npz,
        target_partition_name=args.partition,
    )
    pred_indices = predict_mlp_indices(model, X_target, batch_size=args.batch_size)
    pred_df = build_predictions_frame(target_df["projectID"], pred_indices, idx_to_code, level=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path, index=False)
    print(f"Guardado: {out_path} ({len(pred_df)} filas)")


if __name__ == "__main__":
    main()