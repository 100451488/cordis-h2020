"""Preprocesamiento de texto para TF-IDF (y, opcionalmente, Word2Vec).

Cada resumen se transforma de forma independiente, sin estimar ningún
parámetro a partir del corpus: tokenización y lematización con spaCy,
minúsculas y eliminación de stopwords, puntuación, números y tokens de
menos de tres caracteres. Por eso puede aplicarse a todos los proyectos
antes de separar train, validación y test sin fuga de información. Los
parámetros que sí dependen del corpus (vocabulario, IDF, min_df, max_df)
se ajustan después solo con train, en src/tfidf_lr.py.

Los tokens se guardan en una caché local fuera de Git, porque lematizar
unos 32.000 resúmenes tarda varios minutos.

Uso, desde la raíz del proyecto:

    python -m src.preprocessing
"""

import hashlib
import json
import time
from pathlib import Path

CACHE_PATH = Path("artifacts/tokens/summary_tokens_spacy.json")
SPACY_MODEL = "en_core_web_sm"
MIN_TOKEN_LENGTH = 3


def load_nlp():
    """Carga spaCy sin los componentes que no hacen falta para lematizar."""
    import spacy

    return spacy.load(SPACY_MODEL, disable=["parser", "ner"])


def clean_doc(doc):
    """Convierte un Doc de spaCy en una lista de lemas útiles."""
    return [
        token.lemma_.lower()
        for token in doc
        if token.is_alpha
        and not token.is_stop
        and len(token) >= MIN_TOKEN_LENGTH
    ]


def tokenize_texts(texts, nlp=None, batch_size=256, n_process=1):
    """Devuelve una lista de tokens por texto, en el mismo orden."""
    nlp = nlp or load_nlp()
    texts = ["" if text is None else str(text) for text in texts]
    return [
        clean_doc(doc)
        for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process)
    ]


def _ids_fingerprint(project_ids, summaries):
    digest = hashlib.sha256()
    for project_id, summary in zip(project_ids, summaries):
        digest.update(str(project_id).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(summary).encode("utf-8"))
        digest.update(b"\x01")
    return digest.hexdigest()


def build_or_load_tokens(project_ids, summaries, n_process=1, verbose=True):
    """Devuelve {projectID: tokens}, reutilizando la caché si es válida.

    La caché se invalida si cambian los IDs, los resúmenes, la versión de
    spaCy, el modelo o las reglas de limpieza.
    """
    import spacy

    project_ids = [str(project_id) for project_id in project_ids]
    summaries = [str(summary) for summary in summaries]

    nlp = load_nlp()
    signature = {
        "input_sha256": _ids_fingerprint(project_ids, summaries),
        "spacy_version": spacy.__version__,
        "model": SPACY_MODEL,
        "model_version": nlp.meta.get("version"),
        "min_token_length": MIN_TOKEN_LENGTH,
        "rules": "lemma_lower, is_alpha, not is_stop, len>=3",
    }

    if CACHE_PATH.is_file():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("signature") == signature:
            if verbose:
                print(f"Tokens leídos de la caché: {CACHE_PATH}")
            return cached["tokens"], signature
        if verbose:
            print("La caché no corresponde a los datos o versiones actuales; "
                  "se regenera.")

    if verbose:
        print(f"Lematizando {len(summaries)} resúmenes con spaCy "
              f"(puede tardar varios minutos)...")
    start = time.perf_counter()
    token_lists = tokenize_texts(summaries, nlp=nlp, n_process=n_process)
    elapsed = time.perf_counter() - start

    tokens = dict(zip(project_ids, token_lists))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps({
            "signature": signature,
            "seconds": round(elapsed, 1),
            "tokens": tokens,
        }),
        encoding="utf-8",
    )

    if verbose:
        print(f"Tokens guardados en {CACHE_PATH} ({elapsed:.0f} s).")
    return tokens, signature


def main():
    from src.load_splits import load_splits

    split_df = load_splits()
    split_df = split_df.loc[split_df["split"].isin(["train", "val"])]
    tokens, _ = build_or_load_tokens(
        split_df["projectID"].astype(str), split_df["summary"]
    )

    lengths = [len(tokens[str(pid)]) for pid in split_df["projectID"]]
    empty = sum(length == 0 for length in lengths)
    print(f"Proyectos: {len(lengths)}")
    print(f"Tokens por resumen: mediana {sorted(lengths)[len(lengths) // 2]}, "
          f"mínimo {min(lengths)}, máximo {max(lengths)}")
    print(f"Resúmenes sin ningún token útil: {empty}")


if __name__ == "__main__":
    main()
