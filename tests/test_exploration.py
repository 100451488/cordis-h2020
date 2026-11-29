import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.exploration import (
    compute_train_exploration,
    count_unique_countries,
    save_exploration_figures,
)


def _synthetic_split_df():
    return pd.DataFrame(
        [
            {
                "projectID": 1,
                "split": "train",
                "summary": "short text example",
                "label_code_l1": "1",
                "label_name_l1": "natural sciences",
                "label_code_l2": "1.1",
                "label_name_l2": "mathematics",
                "totalCost": 100000.0,
                "ecMaxContribution": 90000.0,
                "startDate": "2020-01-01",
                "endDate": "2021-01-01",
                "coordinatorCountry": "ES",
                "countryContr": "ES|90000.0 US|0.0 ES|0.0",
                "fundingScheme": "RIA",
            },
            {
                "projectID": 2,
                "split": "train",
                "summary": "another summary with more words here",
                "label_code_l1": "2",
                "label_name_l1": "engineering",
                "label_code_l2": "2.1",
                "label_name_l2": "civil engineering",
                "totalCost": -5.0,
                "ecMaxContribution": 0.0,
                "startDate": "2020-06-01",
                "endDate": "2020-05-01",
                "coordinatorCountry": "DE",
                "countryContr": "DE|50000.0 FR|25000.0",
                "fundingScheme": "IA",
            },
            {
                "projectID": 3,
                "split": "test",
                "summary": "test row must be ignored",
                "label_code_l1": "9",
                "label_name_l1": "test_only",
                "label_code_l2": "9.9",
                "label_name_l2": "test_only_l2",
                "totalCost": 999999.0,
                "ecMaxContribution": 999999.0,
                "startDate": "2020-01-01",
                "endDate": "2022-01-01",
                "coordinatorCountry": "ZZ",
                "countryContr": "ZZ|1.0",
                "fundingScheme": "TEST",
            },
        ]
    )


class ExplorationTests(unittest.TestCase):
    def test_count_unique_countries_includes_zero_contribution(self):
        self.assertEqual(count_unique_countries("ES|100.0 US|0.0 ES|0.0"), 2)
        self.assertEqual(count_unique_countries(None), 0)
        self.assertEqual(count_unique_countries(""), 0)

    def test_exploration_uses_only_train_and_flags_negatives(self):
        results = compute_train_exploration(_synthetic_split_df())
        self.assertEqual(results["summary_stats"].loc[0, "projects_train"], 2)
        self.assertNotIn("9.9", set(results["class_l2"]["label_code_l2"]))

        audit = results["metadata_audit"].set_index("variable")
        self.assertEqual(audit.loc["totalCost", "negative_count"], 1)
        self.assertEqual(audit.loc["ecMaxContribution", "zero_count"], 1)
        self.assertEqual(audit.loc["duration_days", "negative_count"], 1)
        self.assertEqual(audit.loc["n_countries", "min"], 2.0)

    def test_save_exploration_figures_creates_all_pngs(self):
        results = compute_train_exploration(_synthetic_split_df())
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_exploration_figures(results, Path(tmp))
            self.assertEqual(len(paths), 4)
            for p in paths:
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
