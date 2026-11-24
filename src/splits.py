"""Construcción de la partición común de CORDIS.

La división inicial es estratificada por nivel 2. Todavía debe repararse
para mantener juntos los proyectos con el mismo resumen normalizado.
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def summary_group(summary):
    """Devuelve un hash estable del resumen con espacios normalizados.

    Esta transformación se usa solo para detectar duplicados:
    no modifica el texto original que recibirán los modelos.
    """
    if not isinstance(summary, str):
        raise ValueError("Hay un resumen que no es texto.")

    normalized = " ".join(summary.split())

    if not normalized:
        raise ValueError("Hay un resumen vacío.")

    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def make_initial_split(prepared_df, seed=42):
    """Crea una división inicial aproximada 70/15/15 por filas.

    Usa la misma semilla y un orden fijo de projectID. Devuelve una copia.
    Los grupos duplicados todavía pueden quedar separados: hay que reparar
    y validar el resultado antes de utilizarlo o guardarlo como definitivo.
    """
    required = [
        "projectID",
        "summary",
        "label_code_l1",
        "label_code_l2",
    ]

    missing = [column for column in required if column not in prepared_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas necesarias: {missing}")

    if prepared_df["projectID"].isna().any():
        raise ValueError("Hay projectID ausentes.")

    # Orden determinista independiente del orden de entrada.
    ordered = prepared_df.sort_values(
        "projectID",
        key=lambda values: values.map(int),
        kind="stable",
    ).reset_index(drop=True).copy()

    if ordered["projectID"].astype(str).duplicated().any():
        raise ValueError("Hay projectID duplicados.")

    ordered["summary_group"] = ordered["summary"].map(summary_group)

    positions = np.arange(len(ordered))
    labels = ordered["label_code_l2"].astype(str).to_numpy()

    # Primero se reserva aproximadamente el 30 %.
    train_idx, remaining_idx = train_test_split(
        positions,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )

    # Después se divide ese 30 % por igual entre validación y test.
    val_idx, test_idx = train_test_split(
        remaining_idx,
        test_size=0.50,
        random_state=seed,
        stratify=labels[remaining_idx],
    )

    split = np.empty(len(ordered), dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"

    ordered["split"] = split
    return ordered


def repair_duplicate_groups(initial_df):
    """Mantiene juntos los resúmenes repetidos de la división inicial.

    La elección usa únicamente grupos, etiquetas y tamaños. Si no encuentra
    una opción que conserve todas las clases, se detiene para revisarlo.
    """
    required = ["projectID", "summary_group", "label_code_l2", "split"]
    missing = [column for column in required if column not in initial_df.columns]

    if missing:
        raise ValueError(f"Faltan columnas para reparar: {missing}")

    repaired = initial_df.reset_index(drop=True).copy()
    split_names = ["train", "val", "test"]
    proportions = np.array([0.70, 0.15, 0.15])

    if not repaired["split"].isin(split_names).all():
        raise ValueError("Hay valores de split no reconocidos.")

    labels = repaired["label_code_l2"].astype(str)
    classes = sorted(labels.unique(), key=int)
    class_to_index = {code: i for i, code in enumerate(classes)}
    class_ids = labels.map(class_to_index).to_numpy(dtype=int)

    split_to_index = {name: i for i, name in enumerate(split_names)}
    assignments = repaired["split"].map(split_to_index).to_numpy(dtype=int, copy=True)

    # Conteo actual de proyectos por partición y clase.
    counts = np.stack([
        np.bincount(
            class_ids[assignments == split_id],
            minlength=len(classes),
        )
        for split_id in range(len(split_names))
    ])

    if (counts == 0).any():
        raise ValueError(
            "La división inicial ya tiene alguna clase ausente. "
            "Hay que revisar el método antes de reparar."
        )

    totals = counts.sum(axis=0)
    target_counts = proportions[:, None] * totals[None, :]
    target_sizes = proportions * len(repaired)

    def deviation(candidate_counts):
        """Desviación respecto a soportes y tamaños aproximados."""
        class_error = (
            (candidate_counts - target_counts) ** 2
            / np.maximum(target_counts, 1)
        ).sum()

        candidate_sizes = candidate_counts.sum(axis=1)
        size_error = (
            (candidate_sizes - target_sizes) ** 2
            / np.maximum(target_sizes, 1)
        ).sum()

        return float(class_error + size_error)

    changes = []

    # sort=True fija el orden en que se resuelven los grupos.
    groups = repaired.groupby("summary_group", sort=True).indices

    for group_hash, positions in groups.items():
        positions = np.asarray(positions, dtype=int)

        if len(positions) < 2:
            continue

        previous_assignments = assignments[positions].copy()

        # Si el grupo ya está unido, no se mueve.
        if len(np.unique(previous_assignments)) == 1:
            continue

        # Quitamos temporalmente todos sus miembros de los conteos.
        base_counts = counts.copy()

        for split_id in range(len(split_names)):
            positions_in_split = positions[previous_assignments == split_id]
            base_counts[split_id] -= np.bincount(
                class_ids[positions_in_split],
                minlength=len(classes),
            )

        group_counts = np.bincount(
            class_ids[positions],
            minlength=len(classes),
        )

        candidates = []

        for destination in range(len(split_names)):
            candidate_counts = base_counts.copy()
            candidate_counts[destination] += group_counts

            # Todas las clases deben seguir presentes en los tres conjuntos.
            if (candidate_counts <= 0).any():
                continue

            # destination desempata en el orden train, val, test.
            candidates.append((
                deviation(candidate_counts),
                destination,
                candidate_counts,
            ))

        if not candidates:
            raise ValueError(
                f"No se puede reparar el grupo {group_hash} sin dejar "
                "alguna clase ausente. Revisar el método de división."
            )

        _, destination, counts = min(candidates, key=lambda item: (item[0], item[1]))
        assignments[positions] = destination

        changes.append({
            "summary_group": group_hash,
            "group_size": len(positions),
            "destination": split_names[destination],
            "different_l2_labels": len(np.unique(class_ids[positions])) > 1,
        })

    repaired["split"] = [split_names[i] for i in assignments]

    changes_df = pd.DataFrame(
        changes,
        columns=[
            "summary_group",
            "group_size",
            "destination",
            "different_l2_labels",
        ],
    )

    return repaired, changes_df


def validate_split(prepared_df, split_df):
    """Comprueba IDs, grupos duplicados y presencia de todas las clases.

    Devuelve una tabla de soporte por categoría y partición.
    Lanza ValueError si alguna comprobación no se cumple.
    """
    split_names = ["train", "val", "test"]
    required = [
        "projectID",
        "summary",
        "summary_group",
        "label_code_l1",
        "label_code_l2",
        "split",
    ]

    missing = [column for column in required if column not in split_df.columns]
    if missing:
        raise ValueError(f"Faltan columnas para validar: {missing}")

    if prepared_df["projectID"].isna().any() or split_df["projectID"].isna().any():
        raise ValueError("Hay projectID ausentes.")

    original_ids = prepared_df["projectID"].astype(str)
    split_ids = split_df["projectID"].astype(str)

    if original_ids.duplicated().any() or split_ids.duplicated().any():
        raise ValueError("Hay projectID duplicados.")

    if len(split_ids) != len(original_ids) or set(split_ids) != set(original_ids):
        raise ValueError("La unión de particiones no coincide con los proyectos válidos.")

    if set(split_df["split"]) != set(split_names):
        raise ValueError("Falta alguna partición o hay nombres no reconocidos.")

    # Verificamos que los hashes correspondan al texto original conservado.
    computed_groups = split_df["summary"].map(summary_group)
    if not computed_groups.astype("string").equals(split_df["summary_group"].astype("string")):
        raise ValueError("Algún summary_group no coincide con su resumen.")

    # Un grupo no puede estar en dos particiones diferentes.
    groups_per_split = split_df.groupby("summary_group")["split"].nunique()
    if (groups_per_split > 1).any():
        raise ValueError("Hay resúmenes duplicados en distintas particiones.")

    # Comprobar que la etiqueta L1 y L2 no cambió al dividir.
    original_labels = prepared_df.copy()
    original_labels.index = original_labels["projectID"].astype(str)

    divided_labels = split_df.copy()
    divided_labels.index = divided_labels["projectID"].astype(str)

    for column in ["summary", "label_code_l1", "label_code_l2"]:
        expected = original_labels.loc[divided_labels.index, column].astype(str)
        actual = divided_labels[column].astype(str)

        if not expected.equals(actual):
            raise ValueError(f"Las etiquetas {column} no coinciden por projectID.")

    support = pd.crosstab(split_df["label_code_l2"], split_df["split"])
    support = support.reindex(columns=split_names, fill_value=0)

    if (support == 0).any().any():
        raise ValueError("Hay alguna clase ausente en al menos una partición.")

    support.index.name = "label_code_l2"
    return support.reset_index()
