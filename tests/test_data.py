"""Pruebas pequeñas de etiquetado con datos inventados."""

import unittest

import pandas as pd

from src.data import (
    PROJECT_COLUMNS,
    build_taxonomy,
    normalize_code,
    parse_euroscivoc_codes,
    prepare_projects,
)


def synthetic_taxonomy():
    """Dos raíces y sus categorías, inventadas para las pruebas."""
    return pd.DataFrame(
        [
            ("/Área A", "Área A", 10, "/10"),
            ("/Área A/Tema A1", "Tema A1", 11, "/10/11"),
            ("/Área A/Tema A1/Subtema", "Subtema", 111, "/10/11/111"),
            ("/Área B", "Área B", 20, "/20"),
            ("/Área B/Tema B1", "Tema B1", 21, "/20/21"),
        ],
        columns=["full_path", "title", "code", "full_code"],
    )


def synthetic_projects(code_lists):
    rows = []

    for project_id, codes in enumerate(code_lists, start=1):
        row = dict.fromkeys(PROJECT_COLUMNS)
        row["projectID"] = project_id
        row["summary"] = f"Resumen sintético {project_id}"
        row["euroSciVocCode"] = codes
        rows.append(row)

    return pd.DataFrame(rows, columns=PROJECT_COLUMNS)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.code_to_path, self.l2_to_l1, _ = build_taxonomy(
            synthetic_taxonomy()
        )

    def test_normalize_code_rejects_fraction_and_boolean(self):
        self.assertEqual(normalize_code(11.0), "11")
        self.assertEqual(normalize_code("0011"), "11")

        for invalid in [11.5, True, -1]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    normalize_code(invalid)

    def test_parser_preserves_invalid_position_and_does_not_execute_code(self):
        codes, issues = parse_euroscivoc_codes("[1.5, 111]")
        self.assertEqual(codes, [None, "111"])
        self.assertEqual(issues[0]["kind"], "invalid_code")

        codes, issues = parse_euroscivoc_codes("__import__('os').getcwd()")
        self.assertEqual(codes, [])
        self.assertEqual(issues[0]["kind"], "malformed_list")

    def test_first_valid_uses_same_term_for_root_and_category(self):
        # La primera raíz es de B; el segundo candidato pertenece a A.
        projects_df = synthetic_projects(["[20, 111, 21, 111]"])
        original = projects_df.copy(deep=True)

        prepared, exclusions, issues, comparison = prepare_projects(
            projects_df, self.code_to_path
        )

        self.assertEqual(prepared.loc[0, "label_code_l2"], "11")
        self.assertEqual(prepared.loc[0, "label_code_l1"], "10")
        self.assertEqual(prepared.loc[0, "selected_euroscivoc_code"], "111")
        self.assertEqual(prepared.loc[0, "all_label_codes_l2"], ["11", "21"])
        self.assertEqual(prepared.loc[0, "all_label_codes_l1"], ["10", "20"])
        self.assertTrue(comparison.loc[0, "recovered"])
        self.assertTrue(pd.isna(comparison.loc[0, "first_code_only"]))
        self.assertTrue(exclusions.empty)

        pd.testing.assert_frame_equal(projects_df, original)

    def test_empty_missing_unknown_and_root_do_not_invent_labels(self):
        projects_df = synthetic_projects(["[]", None, "[999]", "[10]"])

        prepared, exclusions, _, _ = prepare_projects(
            projects_df, self.code_to_path
        )

        self.assertTrue(prepared.empty)
        self.assertEqual(len(exclusions), 4)

    def test_taxonomy_rejects_conflicting_paths(self):
        taxonomy = synthetic_taxonomy()
        # El código 11 pasa a aparecer bajo una raíz incompatible.
        taxonomy.loc[1, "full_code"] = "/20/11"

        with self.assertRaises(ValueError):
            build_taxonomy(taxonomy)


if __name__ == "__main__":
    unittest.main()
