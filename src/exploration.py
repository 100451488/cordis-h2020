"""Análisis exploratorio sobre la partición de entrenamiento (T04)."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.check_split_identity import canonical_sha256
from src.load_splits import load_splits
from src.phase1 import sha256_file, write_json


REQUIRED_COLUMNS = [
    "projectID",
    "split",
    "summary",
    "label_code_l1",
    "label_name_l1",
    "label_code_l2",
    "label_name_l2",
    "totalCost",
    "ecMaxContribution",
    "startDate",
    "endDate",
    "coordinatorCountry",
    "countryContr",
    "fundingScheme",
]


def count_unique_countries(value):
    """Cuenta países únicos en countryContr, incluso con contribución cero."""
    if pd.isna(value):
        return 0
    countries = set()
    for token in str(value).split():
        code = token.split("|", 1)[0].strip()
        if code:
            countries.add(code)
    return len(countries)


def _compute_duration_days(df):
    """Calcula la duración en días entre endDate y startDate."""
    start = pd.to_datetime(df["startDate"], errors="coerce")
    end = pd.to_datetime(df["endDate"], errors="coerce")
    return (end - start).dt.total_seconds() / 86400.0


def _numeric_audit_row(name, series):
    """Resume nulos, negativos, ceros y cuantiles de una serie numérica."""
    valid = series.dropna()
    return {
        "variable": name,
        "type": "numeric",
        "total_rows": int(len(series)),
        "null_count": int(series.isna().sum()),
        "null_pct": round(float(series.isna().mean() * 100.0), 4),
        "negative_count": int((valid < 0).sum()),
        "zero_count": int((valid == 0).sum()),
        "unique_count": int(valid.nunique()),
        "min": float(valid.min()) if len(valid) else np.nan,
        "p50": float(valid.quantile(0.50)) if len(valid) else np.nan,
        "p95": float(valid.quantile(0.95)) if len(valid) else np.nan,
        "max": float(valid.max()) if len(valid) else np.nan,
    }


def _categorical_audit_row(name, series):
    """Resume nulos y cardinalidad de una serie categórica."""
    valid = series.dropna().astype(str).str.strip()
    valid = valid[valid != ""]
    return {
        "variable": name,
        "type": "categorical",
        "total_rows": int(len(series)),
        "null_count": int(series.isna().sum()),
        "null_pct": round(float(series.isna().mean() * 100.0), 4),
        "negative_count": 0,
        "zero_count": 0,
        "unique_count": int(valid.nunique()),
        "min": np.nan,
        "p50": np.nan,
        "p95": np.nan,
        "max": np.nan,
    }


def compute_train_exploration(split_df):
    """Calcula tablas agregadas de exploración exclusivamente sobre train."""
    missing = [col for col in REQUIRED_COLUMNS if col not in split_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    train_df = split_df[split_df["split"] == "train"].copy()
    if train_df.empty:
        raise ValueError("La partición train está vacía.")

    n_train = len(train_df)

    # Distribución de clases L1 y L2 en train.
    class_l1 = (
        train_df.groupby(["label_code_l1", "label_name_l1"], as_index=False)
        .size()
        .rename(columns={"size": "projects_train"})
        .sort_values(["projects_train", "label_code_l1"], ascending=[False, True])
        .reset_index(drop=True)
    )
    class_l1["pct_train"] = (class_l1["projects_train"] / n_train * 100.0).round(4)

    class_l2 = (
        train_df.groupby(
            ["label_code_l2", "label_name_l2", "label_code_l1"], as_index=False
        )
        .size()
        .rename(columns={"size": "projects_train"})
        .sort_values(["projects_train", "label_code_l2"], ascending=[False, True])
        .reset_index(drop=True)
    )
    class_l2["pct_train"] = (class_l2["projects_train"] / n_train * 100.0).round(4)

    # Longitud de summary en palabras y caracteres.
    summaries = train_df["summary"].fillna("").astype(str)
    word_counts = summaries.str.split().str.len()
    char_counts = summaries.str.len()

    summary_stats = pd.DataFrame(
        [
            {
                "projects_train": n_train,
                "words_min": int(word_counts.min()),
                "words_p50": float(word_counts.quantile(0.50)),
                "words_p75": float(word_counts.quantile(0.75)),
                "words_p90": float(word_counts.quantile(0.90)),
                "words_p95": float(word_counts.quantile(0.95)),
                "words_p99": float(word_counts.quantile(0.99)),
                "words_max": int(word_counts.max()),
                "words_mean": round(float(word_counts.mean()), 2),
                "chars_p50": float(char_counts.quantile(0.50)),
                "chars_p95": float(char_counts.quantile(0.95)),
                "pct_over_256_words": round(
                    float((word_counts > 256).mean() * 100.0), 4
                ),
                "pct_over_384_words": round(
                    float((word_counts > 384).mean() * 100.0), 4
                ),
            }
        ]
    )

    # Auditoría de metadatos en train.
    duration_days = _compute_duration_days(train_df)
    n_countries = train_df["countryContr"].apply(count_unique_countries)

    metadata_rows = [
        _numeric_audit_row("totalCost", pd.to_numeric(train_df["totalCost"], errors="coerce")),
        _numeric_audit_row(
            "ecMaxContribution",
            pd.to_numeric(train_df["ecMaxContribution"], errors="coerce"),
        ),
        _numeric_audit_row("duration_days", duration_days),
        _numeric_audit_row("n_countries", n_countries),
        _categorical_audit_row("coordinatorCountry", train_df["coordinatorCountry"]),
        _categorical_audit_row("fundingScheme", train_df["fundingScheme"]),
    ]
    metadata_audit = pd.DataFrame(metadata_rows)

    return {
        "class_l1": class_l1,
        "class_l2": class_l2,
        "summary_stats": summary_stats,
        "metadata_audit": metadata_audit,
        "_train_df": train_df,
        "_word_counts": word_counts,
        "_duration_days": duration_days,
        "_n_countries": n_countries,
    }


def save_exploration_figures(results, figures_dir):
    """Genera las figuras exploratorias agregadas de train."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_df = results["_train_df"]
    class_l1 = results["class_l1"]
    class_l2 = results["class_l2"]
    word_counts = results["_word_counts"]
    duration_days = results["_duration_days"]
    n_countries = results["_n_countries"]

    paths = []

    # 1. Distribución L1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered_l1 = class_l1.sort_values("projects_train", ascending=True)
    ax.barh(ordered_l1["label_name_l1"], ordered_l1["projects_train"], color="#2b5c8f")
    ax.set_xlabel("Proyectos en train")
    ax.set_title("Distribución de clases EuroSciVoc Nivel 1 (train)")
    fig.tight_layout()
    p1 = figures_dir / "train_class_distribution_l1.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. Distribución L2
    fig, ax = plt.subplots(figsize=(9, 10))
    ordered_l2 = class_l2.sort_values("projects_train", ascending=True)
    ax.barh(ordered_l2["label_name_l2"], ordered_l2["projects_train"], color="#3b7a57")
    ax.set_xlabel("Proyectos en train")
    ax.set_title("Distribución de las 39 clases EuroSciVoc Nivel 2 (train)")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    p2 = figures_dir / "train_class_distribution_l2.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    # 3. Longitud de summary en palabras
    fig, ax = plt.subplots(figsize=(8, 4.5))
    p50 = float(word_counts.quantile(0.50))
    p95 = float(word_counts.quantile(0.95))
    ax.hist(word_counts, bins=50, color="#4c72b0", edgecolor="white")
    ax.axvline(p50, color="#dd8452", linestyle="--", linewidth=1.8, label=f"Mediana: {p50:.0f}")
    ax.axvline(p95, color="#c44e52", linestyle="--", linewidth=1.8, label=f"p95: {p95:.0f}")
    ax.set_xlabel("Palabras en summary")
    ax.set_ylabel("Número de proyectos")
    ax.set_title("Longitud de los resúmenes en palabras (train)")
    ax.legend()
    fig.tight_layout()
    p3 = figures_dir / "train_summary_length_words.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths.append(p3)

    # 4. Resumen de metadatos en train
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ec = pd.to_numeric(train_df["ecMaxContribution"], errors="coerce").dropna()
    ec_nonneg = ec[ec >= 0]
    axes[0, 0].hist(np.log1p(ec_nonneg), bins=40, color="#4c72b0", edgecolor="white")
    axes[0, 0].set_title("log1p(ecMaxContribution) (>= 0)")
    axes[0, 0].set_xlabel("log1p(EUR)")

    dur_years = (duration_days.dropna() / 365.25)
    dur_years = dur_years[(dur_years >= 0) & (dur_years <= 15)]
    axes[0, 1].hist(dur_years, bins=35, color="#55a868", edgecolor="white")
    axes[0, 1].set_title("Duración del proyecto (años)")
    axes[0, 1].set_xlabel("Años")

    top_countries = (
        train_df["coordinatorCountry"]
        .dropna()
        .astype(str)
        .value_counts()
        .head(10)
        .sort_values(ascending=True)
    )
    axes[1, 0].barh(top_countries.index, top_countries.values, color="#8172b3")
    axes[1, 0].set_title("Top 10 países coordinadores")
    axes[1, 0].set_xlabel("Proyectos")

    axes[1, 1].hist(
        n_countries.clip(upper=30),
        bins=range(0, 32),
        color="#ccb974",
        edgecolor="white",
        align="left",
    )
    axes[1, 1].set_title("Países únicos en countryContr (tope visual 30)")
    axes[1, 1].set_xlabel("Número de países")

    fig.suptitle("Exploración de metadatos en train", fontsize=13)
    fig.tight_layout()
    p4 = figures_dir / "train_metadata_overview.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    paths.append(p4)

    return paths


def main():
    config_path = Path("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    tables_dir = Path(config["paths"]["tables"])
    figures_dir = Path("results/figures")
    run_path = Path(config["paths"]["runs"]) / "exploration_manifest.json"

    table_paths = {
        "class_l1": tables_dir / "train_class_distribution_l1.csv",
        "class_l2": tables_dir / "train_class_distribution_l2.csv",
        "summary_stats": tables_dir / "train_summary_length_stats.csv",
        "metadata_audit": tables_dir / "train_metadata_audit.csv",
    }
    figure_names = [
        "train_class_distribution_l1.png",
        "train_class_distribution_l2.png",
        "train_summary_length_words.png",
        "train_metadata_overview.png",
    ]
    planned_paths = [*table_paths.values(), *(figures_dir / name for name in figure_names), run_path]
    existing = [str(p) for p in planned_paths if p.exists()]
    if existing:
        raise FileExistsError(
            "Ya existen resultados de exploración; no se ha sobrescrito ninguno: "
            + ", ".join(existing)
        )

    split_df = load_splits()
    results = compute_train_exploration(split_df)

    tables_dir.mkdir(parents=True, exist_ok=True)
    for key, path in table_paths.items():
        results[key].to_csv(path, index=False)

    figure_paths = save_exploration_figures(results, figures_dir)
    split_hash, row_count = canonical_sha256("data/splits/assignments.csv")

    output_paths = [*table_paths.values(), *figure_paths]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "exploracion_train_t04",
        "split_used": "train",
        "total_project_count": int(row_count),
        "train_project_count": int(len(results["_train_df"])),
        "split_canonical_sha256": split_hash,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "output_sha256": {
            p.as_posix(): sha256_file(p) for p in output_paths
        },
    }
    run_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(run_path, manifest)

    print(f"Exploración completada sobre {len(results['_train_df'])} proyectos de train.")
    print("Tablas guardadas en:", tables_dir)
    print("Figuras guardadas en:", figures_dir)
    print("Manifiesto guardado en:", run_path)


if __name__ == "__main__":
    main()
