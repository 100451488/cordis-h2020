"""Inferencia reproducible desde checkpoints guardados de DistilBERT fine-tuned (L2 y L1).

Recarga los pesos congelados (`distilbert_finetuned_best.pt` para L2 o
`distilbert_finetuned_l1_best.pt` para L1) sobre la revisión fija de Hugging Face
`12040accade4e8a0f71eabdb258fecc2e7e948be` sin reentrenar.

<<<<<<< HEAD
Uso desde la raíz del proyecto (recomendado con GPU):
    python -m src.infer_finetuning_test --level 2 --checkpoint checkpoints/distilbert_finetuned_best.pt --partition val --reference-val-csv results/predictions/finetuning_l2_val.csv
    python -m src.infer_finetuning_test --level 1 --checkpoint checkpoints/distilbert_finetuned_l1_best.pt --partition val --reference-val-csv results/predictions/finetuning_l1_val.csv
=======
Protocolo de seguridad:
- Por defecto predice sobre `val` (`--partition val`) para auditar el checkpoint.
- Con `--reference-val-csv` comprueba coincidencia exacta 4.799/4.799 en `val`
  antes de generar las predicciones de `test`.
- Usa el orden canónico de clases de `data/processed/class_maps.json`.

Uso desde la raíz del proyecto (recomendado con GPU):
    python -m src.infer_finetuning_test --level 2 --checkpoint checkpoints/distilbert_finetuned_best.pt --partition test
    python -m src.infer_finetuning_test --level 1 --checkpoint checkpoints/distilbert_finetuned_l1_best.pt --partition test
>>>>>>> origin/main
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 512


def load_canonical_index_to_code(level: int, config_path: Path = Path("config.json")) -> list[str]:
    """Lee el mapeo canónico índice -> código EuroSciVoc desde `class_maps.json`."""
    if level not in (1, 2):
        raise ValueError(f"El nivel debe ser 1 o 2, recibido: {level}")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    maps_path = Path(config["paths"]["processed"]) / "class_maps.json"
    maps = json.loads(maps_path.read_text(encoding="utf-8"))
    idx_to_code = [str(c) for c in maps[f"level{level}"]["index_to_code"]]
    expected = 39 if level == 2 else 6
    if len(idx_to_code) != expected:
        raise ValueError(f"Se esperaban {expected} clases en L{level}, encontradas {len(idx_to_code)}.")
    return idx_to_code


def build_predictions_frame(project_ids, pred_indices, idx_to_code: list[str], level: int) -> pd.DataFrame:
    """Construye el DataFrame de predicciones con el esquema oficial del evaluador."""
    pred_col = f"pred_label_code_l{level}"
    pred_codes = [idx_to_code[int(i)] for i in pred_indices]
    return pd.DataFrame(
        {
            "projectID": pd.Series(project_ids, dtype="string").to_numpy(),
            pred_col: np.asarray(pred_codes, dtype=str),
        }
    )


def verify_exact_reference(pred_df: pd.DataFrame, reference_csv: Path, level: int) -> tuple[int, int]:
    """Comprueba coincidencia exacta ID por ID frente a un CSV de validación congelado."""
    pred_col = f"pred_label_code_l{level}"
    ref_df = pd.read_csv(reference_csv, dtype={"projectID": str, pred_col: str})
    merged = ref_df[["projectID", pred_col]].merge(
        pred_df[["projectID", pred_col]],
        on="projectID",
        suffixes=("_ref", "_new"),
        how="outer",
    )
    if merged[f"{pred_col}_ref"].isna().any() or merged[f"{pred_col}_new"].isna().any():
        raise ValueError("Los projectID de referencia y los predichos no coinciden exactamente.")
    n_exact = int((merged[f"{pred_col}_ref"] == merged[f"{pred_col}_new"]).sum())
    return n_exact, len(merged)


def predict_indices_with_checkpoint(
    texts: list[str],
    checkpoint_path: Path,
    *,
    num_labels: int,
    model_name: str = MODEL_NAME,
    revision: str = MODEL_REVISION,
    max_length: int = MAX_LENGTH,
    batch_size: int = 32,
    use_fp16: bool = True,
) -> np.ndarray:
    """Carga un checkpoint PyTorch de DistilBERT y devuelve los índices argmax por texto."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No se encontró el checkpoint: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    encodings = tokenizer(
        ["" if t is None else str(t) for t in texts],
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    class _InferenceDataset(Dataset):
        def __init__(self, enc: dict) -> None:
            self.input_ids = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]

        def __len__(self) -> int:
            return len(self.input_ids)

        def __getitem__(self, idx: int) -> dict:
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
            }

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(
        _InferenceDataset(encodings),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=revision, num_labels=num_labels
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    preds = []
    amp_enabled = use_fp16 and device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(**inputs).logits
            preds.append(logits.argmax(dim=1).cpu().numpy())

    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(1, 2), required=True, help="Nivel EuroSciVoc (1 o 2).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Ruta al archivo .pt del checkpoint.")
    parser.add_argument(
        "--partition",
        choices=("val", "test"),
        default="val",
        help="Partición objetivo (`val` por defecto; `test` solo tras cerrar la selección).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta de salida del CSV (por defecto results/predictions/finetuning_l{level}_{partition}.csv).",
    )
    parser.add_argument(
        "--reference-val-csv",
        type=Path,
        default=None,
        help="CSV de validación congelado para comprobar coincidencia exacta 4.799/4.799 antes de predecir test.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-fp16", action="store_true", help="Desactiva autocast float16 en CUDA.")
    parser.add_argument("--confirm-frozen", action="store_true", help="Confirmaci?n expl?cita tras cerrar #27.")
    parser.add_argument("--decision-commit", default=None, help="SHA de 40 caracteres del acuerdo aprobado.")
    parser.add_argument("--force", action="store_true", help="Sobrescribe el CSV de salida si ya existe.")
    args = parser.parse_args()

    if args.partition == "test":
        if args.reference_val_csv is None:
            parser.error("--partition test requiere --reference-val-csv para auditar validaci?n antes de test.")
        if not args.confirm_frozen or not args.decision_commit or not re.fullmatch(r"[0-9a-f]{40}", args.decision_commit):
            parser.error("--partition test requiere --confirm-frozen y SHA completo en --decision-commit.")
        subprocess.run(["git", "merge-base", "--is-ancestor", args.decision_commit, "HEAD"], check=True)

    out_path = args.output or Path(f"results/predictions/finetuning_l{args.level}_{args.partition}.csv")
    if out_path.exists() and not args.force:
        raise FileExistsError(f"Ya existe {out_path}. Usa --force para sobrescribir.")

    from src.load_splits import load_splits

    split_df = load_splits()
    idx_to_code = load_canonical_index_to_code(args.level)

    if args.reference_val_csv is not None:
        val_df = split_df.loc[split_df["split"].eq("val")].reset_index(drop=True)
        print(f"Auditando checkpoint {args.checkpoint.name} en validación ({len(val_df)} proyectos)...")
        val_indices = predict_indices_with_checkpoint(
            val_df["summary"].fillna("").astype(str).tolist(),
            args.checkpoint,
            num_labels=len(idx_to_code),
            batch_size=args.batch_size,
            use_fp16=not args.no_fp16,
        )
        val_pred_df = build_predictions_frame(val_df["projectID"], val_indices, idx_to_code, args.level)
        n_exact, total = verify_exact_reference(val_pred_df, args.reference_val_csv, args.level)
        print(f"[Auditoría val L{args.level}] Coincidencia exacta: {n_exact}/{total}")
        if n_exact != total:
            raise RuntimeError(
                f"El checkpoint no reproduce exactamente el CSV de validación ({n_exact}/{total})."
            )
        if args.partition == "val":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            val_pred_df.to_csv(out_path, index=False)
            print(f"Guardado: {out_path}")
            return

    target_df = split_df.loc[split_df["split"].eq(args.partition), ["projectID", "summary"]].reset_index(drop=True)
    print(f"Generando predicciones L{args.level} sobre `{args.partition}` ({len(target_df)} proyectos)...")
    pred_indices = predict_indices_with_checkpoint(
        target_df["summary"].fillna("").astype(str).tolist(),
        args.checkpoint,
        num_labels=len(idx_to_code),
        batch_size=args.batch_size,
        use_fp16=not args.no_fp16,
    )
    pred_df = build_predictions_frame(target_df["projectID"], pred_indices, idx_to_code, args.level)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path, index=False)
    print(f"Guardado: {out_path} ({len(pred_df)} filas)")


if __name__ == "__main__":
    main()