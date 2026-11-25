"""Pruebas de particiones con proyectos inventados."""

import unittest

import pandas as pd

from src.splits import (
    make_initial_split,
    repair_duplicate_groups,
    summary_group,
    validate_split,
)


def initial_with_conflicting_group():
    """Dos clases presentes en cada partición y un duplicado separado."""
    rows = []
    project_id = 1

    for split in ["train", "val", "test"]:
        for code, root in [("11", "10"), ("21", "20")]:
            rows.append({
                "projectID": project_id,
                "summary": f"Documento único {project_id}",
                "label_code_l1": root,
                "label_code_l2": code,
                "split": split,
            })
            project_id += 1

    # Mismo resumen, distinta etiqueta y distintas particiones.
    rows.extend([
        {
            "projectID": 7,
            "summary": "Resumen duplicado",
            "label_code_l1": "10",
            "label_code_l2": "11",
            "split": "train",
        },
        {
            "projectID": 8,
            "summary": "  Resumen   duplicado  ",
            "label_code_l1": "20",
            "label_code_l2": "21",
            "split": "val",
        },
    ])

    frame = pd.DataFrame(rows)
    frame["summary_group"] = frame["summary"].map(summary_group)
    return frame


class SplitTests(unittest.TestCase):
    def test_summary_group_normalizes_spaces(self):
        self.assertEqual(
            summary_group("  un   resumen\nbreve "),
            summary_group("un resumen breve"),
        )

        with self.assertRaises(ValueError):
            summary_group("   ")

    def test_repair_keeps_conflicting_labels_together(self):
        initial = initial_with_conflicting_group()
        prepared = initial.drop(columns=["summary_group", "split"])

        repaired, changes = repair_duplicate_groups(initial)
        support = validate_split(prepared, repaired)

        group = repaired.loc[repaired["projectID"].isin([7, 8])]
        self.assertEqual(group["split"].nunique(), 1)
        self.assertEqual(set(group["label_code_l2"]), {"11", "21"})
        self.assertEqual(len(changes), 1)
        self.assertTrue(changes.loc[0, "different_l2_labels"])
        self.assertEqual(len(support), 2)
        self.assertEqual(repaired["projectID"].tolist(), initial["projectID"].tolist())

    def test_validation_rejects_split_duplicates(self):
        initial = initial_with_conflicting_group()
        prepared = initial.drop(columns=["summary_group", "split"])

        with self.assertRaisesRegex(ValueError, "distintas particiones"):
            validate_split(prepared, initial)

    def test_validation_rejects_changed_summary_and_label(self):
        initial = initial_with_conflicting_group()
        prepared = initial.drop(columns=["summary_group", "split"])
        repaired, _ = repair_duplicate_groups(initial)

        changed_summary = repaired.copy()
        changed_summary.loc[0, "summary"] = "Texto diferente"
        changed_summary.loc[0, "summary_group"] = summary_group("Texto diferente")

        with self.assertRaisesRegex(ValueError, "summary"):
            validate_split(prepared, changed_summary)

        changed_label = repaired.copy()
        changed_label.loc[0, "label_code_l2"] = "21"

        with self.assertRaisesRegex(ValueError, "label_code_l2"):
            validate_split(prepared, changed_label)

    def test_initial_split_is_reproducible_with_shuffled_input(self):
        rows = []

        for project_id in range(1, 61):
            code = "11" if project_id <= 30 else "21"
            root = "10" if code == "11" else "20"

            rows.append({
                "projectID": project_id,
                "summary": f"Documento sintético {project_id}",
                "label_code_l1": root,
                "label_code_l2": code,
            })

        prepared = pd.DataFrame(rows)
        shuffled = prepared.sample(frac=1, random_state=7)

        first = make_initial_split(prepared, seed=42)
        second = make_initial_split(shuffled, seed=42)

        self.assertEqual(first["projectID"].tolist(), second["projectID"].tolist())
        self.assertEqual(first["split"].tolist(), second["split"].tolist())

        repaired, changes = repair_duplicate_groups(first)
        self.assertTrue(changes.empty)
        validate_split(prepared, repaired)

    def test_repair_stops_if_group_cannot_move_without_losing_a_class(self):
        rows = []

        for project_id, split in enumerate(["train", "val", "test"], start=1):
            rows.append({
                "projectID": project_id,
                "summary": "Duplicado" if split in {"val", "test"} else "Único",
                "label_code_l1": "10",
                "label_code_l2": "11",
                "split": split,
            })

        initial = pd.DataFrame(rows)
        initial["summary_group"] = initial["summary"].map(summary_group)

        with self.assertRaisesRegex(ValueError, "No se puede reparar"):
            repair_duplicate_groups(initial)


    def test_validation_accepts_same_hashes_with_pandas_string_dtype(self):
        initial = initial_with_conflicting_group()
        prepared = initial.drop(columns=["summary_group", "split"])
        repaired, _ = repair_duplicate_groups(initial)

        # Simula el tipo de cadena obtenido al leer assignments.csv.
        repaired["summary_group"] = repaired["summary_group"].astype("string")

        support = validate_split(prepared, repaired)
        self.assertEqual(len(support), 2)


if __name__ == "__main__":
    unittest.main()
