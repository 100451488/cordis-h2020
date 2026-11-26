"""Pruebas del soporte por clase y grupos con datos inventados."""

import unittest

import pandas as pd

from src.group_support import calculate_group_support


def synthetic_split():
    """Dos clases presentes en las tres particiones."""
    return pd.DataFrame([
        # Dos proyectos de la misma clase y un único grupo.
        (1, "grupo-compartido", "train", "11", "Tema A"),
        (2, "grupo-compartido", "train", "11", "Tema A"),

        # El mismo grupo también aparece con otra etiqueta.
        (3, "grupo-compartido", "train", "21", "Tema B"),

        (4, "grupo-a-val", "val", "11", "Tema A"),
        (5, "grupo-a-test", "test", "11", "Tema A"),
        (6, "grupo-b-val", "val", "21", "Tema B"),
        (7, "grupo-b-test", "test", "21", "Tema B"),
    ], columns=[
        "projectID",
        "summary_group",
        "split",
        "label_code_l2",
        "label_name_l2",
    ])


class GroupSupportTests(unittest.TestCase):
    def test_counts_projects_and_distinct_groups(self):
        split_df = synthetic_split()
        original = split_df.copy(deep=True)

        report = calculate_group_support(split_df).set_index("label_code_l2")

        self.assertEqual(report.loc["11", "projects_train"], 2)
        self.assertEqual(report.loc["11", "groups_train"], 1)
        self.assertEqual(report.loc["11", "projects_total"], 4)

        self.assertEqual(report.loc["21", "projects_train"], 1)
        self.assertEqual(report.loc["21", "groups_train"], 1)
        self.assertEqual(report.loc["21", "projects_total"], 3)

        self.assertEqual(report.loc["11", "groups_test"], 1)
        self.assertEqual(report.loc["21", "groups_test"], 1)

        # La función no debe modificar los datos de entrada.
        pd.testing.assert_frame_equal(split_df, original)

    def test_rejects_duplicate_project_ids(self):
        split_df = synthetic_split()
        split_df.loc[1, "projectID"] = split_df.loc[0, "projectID"]

        with self.assertRaisesRegex(ValueError, "duplicados"):
            calculate_group_support(split_df)

    def test_rejects_conflicting_class_names(self):
        split_df = synthetic_split()
        split_df.loc[1, "label_name_l2"] = "Otro nombre"

        with self.assertRaisesRegex(ValueError, "más de un nombre"):
            calculate_group_support(split_df)

    def test_rejects_missing_partition(self):
        split_df = synthetic_split()
        split_df = split_df.loc[split_df["split"] != "test"]

        with self.assertRaisesRegex(ValueError, "partición"):
            calculate_group_support(split_df)


if __name__ == "__main__":
    unittest.main()
