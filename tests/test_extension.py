import unittest

import numpy as np
import pandas as pd

from src.extension import build_metadata_frame, make_metadata_preprocessor


class ExtensionTests(unittest.TestCase):
    def test_build_metadata_frame_handles_negatives_zeros_and_countries(self):
        df = pd.DataFrame(
            [
                {
                    "totalCost": -100.0,
                    "ecMaxContribution": 0.0,
                    "startDate": "2020-05-01",
                    "endDate": "2020-04-01",
                    "coordinatorCountry": "ES",
                    "countryContr": "ES|0.0 FR|0.0 ES|10.0",
                    "fundingScheme": "RIA",
                },
                {
                    "totalCost": 1000.0,
                    "ecMaxContribution": 500.0,
                    "startDate": "2020-01-01",
                    "endDate": "2021-01-01",
                    "coordinatorCountry": None,
                    "countryContr": None,
                    "fundingScheme": "",
                },
            ]
        )
        meta = build_metadata_frame(df)
        self.assertTrue(np.isnan(meta.loc[0, "log1p_total_cost"]))
        self.assertAlmostEqual(meta.loc[0, "log1p_ec_contribution"], 0.0)
        self.assertTrue(np.isnan(meta.loc[0, "duration_days"]))
        self.assertEqual(meta.loc[0, "n_countries"], 2.0)

        self.assertAlmostEqual(meta.loc[1, "ec_to_cost_ratio"], 0.5)
        self.assertEqual(meta.loc[1, "coordinatorCountry"], "__MISSING__")
        self.assertEqual(meta.loc[1, "fundingScheme"], "__MISSING__")

    def test_metadata_preprocessor_fits_only_on_train_and_handles_unknown(self):
        train_df = pd.DataFrame(
            [
                {
                    "totalCost": 100.0,
                    "ecMaxContribution": 100.0,
                    "startDate": "2020-01-01",
                    "endDate": "2021-01-01",
                    "coordinatorCountry": "ES",
                    "countryContr": "ES|100.0",
                    "fundingScheme": "RIA",
                },
                {
                    "totalCost": 300.0,
                    "ecMaxContribution": 300.0,
                    "startDate": "2020-01-01",
                    "endDate": "2022-01-01",
                    "coordinatorCountry": "DE",
                    "countryContr": "DE|300.0",
                    "fundingScheme": "IA",
                },
            ]
        )
        val_df = pd.DataFrame(
            [
                {
                    "totalCost": None,
                    "ecMaxContribution": 200.0,
                    "startDate": "2021-01-01",
                    "endDate": "2022-01-01",
                    "coordinatorCountry": "ZZ_UNKNOWN",
                    "countryContr": "ZZ|200.0",
                    "fundingScheme": "UNKNOWN_SCHEME",
                }
            ]
        )
        prep = make_metadata_preprocessor()
        X_tr = prep.fit_transform(build_metadata_frame(train_df))
        X_va = prep.transform(build_metadata_frame(val_df))

        self.assertEqual(X_tr.shape[1], X_va.shape[1])
        self.assertFalse(np.isnan(X_tr.toarray() if hasattr(X_tr, "toarray") else X_tr).any())
        self.assertFalse(np.isnan(X_va.toarray() if hasattr(X_va, "toarray") else X_va).any())


if __name__ == "__main__":
    unittest.main()
