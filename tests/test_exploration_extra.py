import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.exploration_extra import compute_extra_eda, save_extra_eda_figures


class ExplorationExtraTests(unittest.TestCase):
    def test_extra_eda_uses_only_train_and_counts_terms_and_years(self):
        df = pd.DataFrame(
            [
                {
                    "projectID": 1,
                    "split": "train",
                    "summary": "quantum computing research quantum sensors",
                    "startDate": "2018-03-01",
                    "coordinatorCountry": "ES",
                },
                {
                    "projectID": 2,
                    "split": "train",
                    "summary": "quantum physics and energy",
                    "startDate": "2019-06-01",
                    "coordinatorCountry": "DE",
                },
                {
                    "projectID": 3,
                    "split": "test",
                    "summary": "forbidden testword testword testword",
                    "startDate": "2099-01-01",
                    "coordinatorCountry": "ZZ",
                },
            ]
        )
        eda = compute_extra_eda(df, top_n_terms=5, top_n_countries=5)
        self.assertEqual(eda["n_train"], 2)
        self.assertNotIn(2099, set(eda["by_year"]["start_year"]))
        self.assertNotIn("ZZ", set(eda["top_countries"]["coordinatorCountry"]))
        self.assertNotIn("testword", set(eda["top_terms"]["term"]))
        self.assertEqual(eda["top_terms"].iloc[0]["term"], "quantum")
        self.assertEqual(eda["top_terms"].iloc[0]["term_frequency"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            paths = save_extra_eda_figures(eda, Path(tmp))
            self.assertEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
