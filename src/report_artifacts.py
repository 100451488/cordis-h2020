"""Generación automática de tablas y figuras consolidadas para el informe y Notebook 04."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


VAL_RUN_SPECS = [
    ("L2", "Baseline mayoritario (L2)", "baseline_l2_val", None, 0.0050, 0.1081),
    ("L2", "TF-IDF + LR", "tfidf_lr_run.json", None, None, None),
    ("L2", "Word2Vec + LR", "w2v_lr_run.json", None, None, None),
    ("L2", "Contexto congelado + LR", "context_lr_run.json", None, None, None),
    ("L2", "MLP + TF-IDF", "mlp_tfidf_run.json", None, None, None),
    ("L2", "MLP + Word2Vec (300d)", "mlp_w2v_run.json", None, None, None),
    ("L2", "MLP + Word2Vec (200d)", "mlp_w2v200_run.json", None, None, None),
    ("L2", "MLP + Contexto congelado", "mlp_context_run.json", None, None, None),
    ("L2", "DistilBERT Fine-tuning", "finetuning_run.json", None, None, None),
    ("L1", "Baseline mayoritario (L1)", "baseline_l1_val", None, 0.093755, 0.391332),
    ("L1", "TF-IDF + LR (L1)", "tfidf_lr_l1_run.json", None, None, None),
    ("L1", "Word2Vec + LR (L1)", "w2v_lr_l1_run.json", None, None, None),
    ("L1", "Contexto congelado + LR (L1)", "context_lr_l1_run.json", None, None, None),
    ("L1", "DistilBERT Fine-tuning (L1)", "finetuning_l1_run.json", None, None, None),
]


def collect_validation_summary(runs_dir: Path) -> pd.DataFrame:
    """Reúne en una única tabla las métricas de validación de todos los modelos."""
    rows = []
    for level, label, source, _, fallback_f1, fallback_acc in VAL_RUN_SPECS:
        if source.endswith(".json"):
            path = runs_dir / source
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            best = data.get("best") or data.get("best_config") or {}
            macro_f1 = best.get("macro_f1", best.get("val_macro_f1"))
            accuracy = best.get("accuracy", best.get("val_accuracy"))
            rows.append(
                {
                    "level": level,
                    "model": label,
                    "macro_f1_val": float(macro_f1),
                    "accuracy_val": float(accuracy),
                    "source": path.as_posix(),
                }
            )
        else:
            rows.append(
                {
                    "level": level,
                    "model": label,
                    "macro_f1_val": float(fallback_f1),
                    "accuracy_val": float(fallback_acc),
                    "source": source,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["level", "macro_f1_val"], ascending=[True, False]).reset_index(drop=True)
    return df


def generate_validation_figures(
    val_summary: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Genera gráficas consolidadas de validación, extensión y rendimiento por clase."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Comparación global L1 y L2 en validación
    if not val_summary.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, level, color in [(axes[0], "L2", "#2b5c8f"), (axes[1], "L1", "#3b7a57")]:
            sub = val_summary[val_summary["level"] == level].sort_values("macro_f1_val", ascending=True)
            ax.barh(sub["model"], sub["macro_f1_val"], color=color)
            ax.set_xlabel("Macro-F1 (validación)")
            ax.set_title(f"Nivel {level[1]} ({'39 clases' if level == 'L2' else '6 raíces'})")
            ax.set_xlim(0, max(0.75, float(sub["macro_f1_val"].max()) * 1.12))
            for idx, val in enumerate(sub["macro_f1_val"]):
                ax.text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=8)
        fig.suptitle("Comparativa de modelos en validación (4.799 proyectos)", fontsize=12)
        fig.tight_layout()
        p1 = figures_dir / "validation_models_comparison.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

    # 2. Extensión multimodal en validación
    ext_path = tables_dir / "extension_modality_comparison_val.csv"
    if ext_path.is_file():
        ext_df = pd.read_csv(ext_path).sort_values("macro_f1", ascending=True)
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.barh(ext_df["modality"], ext_df["macro_f1"], color=["#c44e52", "#dd8452", "#4c72b0"])
        ax.set_xlabel("Macro-F1 (validación)")
        ax.set_title("Extensión multimodal en Nivel 2 (validación)")
        ax.set_xlim(0, max(0.45, float(ext_df["macro_f1"].max()) * 1.15))
        for idx, val in enumerate(ext_df["macro_f1"]):
            ax.text(val + 0.006, idx, f"{val:.4f}", va="center", fontsize=9)
        fig.tight_layout()
        p2 = figures_dir / "extension_modality_comparison_val.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    # 3. Top 10 y Bottom 10 clases por F1 en validación (DistilBERT Fine-tuning)
    ft_pc_path = tables_dir / "finetuning_best_per_class_val.csv"
    if ft_pc_path.is_file():
        pc = pd.read_csv(ft_pc_path).sort_values("f1", ascending=False)
        selected = pd.concat([pc.head(10), pc.tail(10)]).drop_duplicates("label_code_l2")
        selected = selected.sort_values("f1", ascending=True)
        fig, ax = plt.subplots(figsize=(9.5, 6.8))
        colors = ["#c44e52" if v < 0.2 else "#2b5c8f" for v in selected["f1"]]
        ax.barh(selected["label_name_l2"], selected["f1"], color=colors)
        ax.set_xlabel("F1 en validación")
        ax.set_title("DistilBERT Fine-tuning L2: mejores y peores clases en validación")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        p3 = figures_dir / "finetuning_l2_per_class_val.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3)

    return generated


def generate_test_figures(tables_dir: Path, figures_dir: Path) -> list[Path]:
    """Genera gráficas agregadas de evaluación final en test (L1, L2 y extensión)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    l2_path = tables_dir / "test_summary_l2.csv"
    l1_path = tables_dir / "test_summary_l1.csv"
    if l2_path.is_file() and l1_path.is_file():
        l2_df = pd.read_csv(l2_path).sort_values("macro_f1", ascending=True)
        l1_df = pd.read_csv(l1_path).sort_values("macro_f1", ascending=True)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        for ax, df, title, color in [
            (axes[0], l2_df, "Nivel 2 (39 clases · test)", "#2b5c8f"),
            (axes[1], l1_df, "Nivel 1 directo (6 raíces · test)", "#3b7a57"),
        ]:
            ax.barh(df["model_key"], df["macro_f1"], color=color)
            ax.set_xlabel("Macro-F1 en test")
            ax.set_title(title)
            ax.set_xlim(0, max(0.75, float(df["macro_f1"].max()) * 1.14))
            for idx, val in enumerate(df["macro_f1"]):
                ax.text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=8)
        fig.suptitle("Evaluación final en test (4.795 proyectos)", fontsize=12)
        fig.tight_layout()
        p1 = figures_dir / "test_models_comparison.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

    ext_path = tables_dir / "test_extension_comparison.csv"
    if ext_path.is_file():
        ext_df = pd.read_csv(ext_path).sort_values("macro_f1", ascending=True)
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.barh(ext_df["model_key"], ext_df["macro_f1"], color=["#c44e52", "#dd8452", "#4c72b0"])
        ax.set_xlabel("Macro-F1 en test")
        ax.set_title("Extensión multimodal en test (4.795 proyectos)")
        ax.set_xlim(0, max(0.48, float(ext_df["macro_f1"].max()) * 1.15))
        for idx, val in enumerate(ext_df["macro_f1"]):
            ax.text(val + 0.006, idx, f"{val:.4f}", va="center", fontsize=9)
        fig.tight_layout()
        p2 = figures_dir / "test_extension_comparison.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    return generated


def main():
    runs_dir = Path("results/runs")
    tables_dir = Path("results/tables")
    figures_dir = Path("results/figures")

    tables_dir.mkdir(parents=True, exist_ok=True)
    val_summary = collect_validation_summary(runs_dir)
    summary_path = tables_dir / "summary_validation_all_models.csv"
    val_summary.to_csv(summary_path, index=False)

    figs = generate_validation_figures(val_summary, tables_dir, figures_dir)
    print("Tabla generada:", summary_path)
    print("Figuras de validación generadas:", ", ".join(str(p) for p in figs))

    test_manifest = runs_dir / "test_evaluation_run.json"
    if test_manifest.is_file():
        test_figs = generate_test_figures(tables_dir, figures_dir)
        print("Figuras de test generadas:", ", ".join(str(p) for p in test_figs))
    else:
        print("Manifiesto de test aún no presente (pendiente de cierre de PR #27).")


if __name__ == "__main__":
    main()
