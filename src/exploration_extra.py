"""EDA complementario sobre train: años, países y términos frecuentes (P1 Issue #28)."""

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
from sklearn.feature_extraction.text import CountVectorizer

from src.check_split_identity import canonical_sha256
from src.load_splits import load_splits
from src.phase1 import sha256_file, write_json


def compute_extra_eda(split_df: pd.DataFrame, top_n_terms: int = 25, top_n_countries: int = 15) -> dict:
    """Calcula distribución por año, top países y términos frecuentes solo sobre train."""
    required = ["projectID", "split", "summary", "startDate", "coordinatorCountry"]
    missing = [c for c in required if c not in split_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    train_df = split_df[split_df["split"] == "train"].copy()
    if train_df.empty:
        raise ValueError("La partición train está vacía.")

    n_train = len(train_df)

    # 1. Proyectos por año de inicio
    years = pd.to_datetime(train_df["startDate"], errors="coerce").dt.year.dropna().astype(int)
    by_year = (
        years.value_counts()
        .sort_index()
        .rename_axis("start_year")
        .reset_index(name="projects_train")
    )
    by_year["pct_train"] = (by_year["projects_train"] / n_train * 100.0).round(4)

    # 2. Top países coordinadores
    countries = (
        train_df["coordinatorCountry"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    countries = countries[countries != ""]
    top_countries = (
        countries.value_counts()
        .head(top_n_countries)
        .rename_axis("coordinatorCountry")
        .reset_index(name="projects_train")
    )
    top_countries["pct_train"] = (top_countries["projects_train"] / n_train * 100.0).round(4)

    # 3. Términos frecuentes en summary (inglés, al menos 3 letras)
    summaries = train_df["summary"].fillna("").astype(str).tolist()
    vec = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        lowercase=True,
    )
    X = vec.fit_transform(summaries)
    vocab = np.array(vec.get_feature_names_out())
    tf = np.asarray(X.sum(axis=0)).ravel()
    df_counts = np.asarray((X > 0).sum(axis=0)).ravel()

    order = np.argsort(tf)[::-1][:top_n_terms]
    top_terms = pd.DataFrame(
        {
            "term": vocab[order],
            "term_frequency": tf[order].astype(int),
            "doc_frequency": df_counts[order].astype(int),
            "doc_pct_train": (df_counts[order] / n_train * 100.0).round(4),
        }
    )

    return {
        "n_train": n_train,
        "by_year": by_year,
        "top_countries": top_countries,
        "top_terms": top_terms,
    }


def save_extra_eda_figures(eda: dict, figures_dir: Path) -> list[Path]:
    """Guarda las figuras de proyectos por año, top países y términos frecuentes."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1. Proyectos por año
    by_year = eda["by_year"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(by_year["start_year"].astype(str), by_year["projects_train"], color="#2b5c8f")
    ax.set_xlabel("Año de inicio (startDate)")
    ax.set_ylabel("Proyectos en train")
    ax.set_title("Distribución temporal de proyectos en train")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    p1 = figures_dir / "train_projects_by_year.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. Top 15 países coordinadores
    top_c = eda["top_countries"].sort_values("projects_train", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_c["coordinatorCountry"], top_c["projects_train"], color="#8172b3")
    ax.set_xlabel("Proyectos en train")
    ax.set_title("Top 15 países coordinadores en train")
    fig.tight_layout()
    p2 = figures_dir / "train_top_countries.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    # 3. Top 25 términos frecuentes
    top_t = eda["top_terms"].sort_values("term_frequency", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top_t["term"], top_t["term_frequency"], color="#3b7a57")
    ax.set_xlabel("Frecuencia total en summary (train)")
    ax.set_title("Top 25 términos más frecuentes en train (sin stopwords)")
    fig.tight_layout()
    p3 = figures_dir / "train_top_terms.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths.append(p3)

    return paths


def main():
    config = json.loads(Path("config.json").read_text(encoding="utf-8"))
    tables_dir = Path(config["paths"]["tables"])
    figures_dir = Path("results/figures")
    run_path = Path(config["paths"]["runs"]) / "exploration_extra_manifest.json"

    table_paths = {
        "by_year": tables_dir / "train_projects_by_year.csv",
        "top_countries": tables_dir / "train_top_countries.csv",
        "top_terms": tables_dir / "train_top_terms.csv",
    }

    split_df = load_splits()
    eda = compute_extra_eda(split_df)

    tables_dir.mkdir(parents=True, exist_ok=True)
    for key, path in table_paths.items():
        eda[key].to_csv(path, index=False)

    figure_paths = save_extra_eda_figures(eda, figures_dir)
    split_hash, row_count = canonical_sha256("data/splits/assignments.csv")

    output_paths = [*table_paths.values(), *figure_paths]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "eda_complementario_train",
        "split_used": "train",
        "total_project_count": int(row_count),
        "train_project_count": int(eda["n_train"]),
        "split_canonical_sha256": split_hash,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "output_sha256": {p.as_posix(): sha256_file(p) for p in output_paths},
    }
    run_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(run_path, manifest)

    print(f"EDA complementario completado sobre {eda['n_train']} proyectos de train.")
    print("Tablas:", ", ".join(str(p) for p in table_paths.values()))
    print("Figuras:", ", ".join(str(p) for p in figure_paths))


if __name__ == "__main__":
    main()
