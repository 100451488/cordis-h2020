import unittest

import numpy as np
import pandas as pd

from src.bootstrap import paired_group_bootstrap


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        ids = [101, 102, 103, 104, 105, 106]
        self.truth = pd.Series(["A", "B", "A", "B", "A", "B"], index=ids)
        self.groups = pd.Series(["g1"] * 4 + ["g2"] * 2, index=ids)
        self.pred_b = pd.Series(["B", "A", "B", "A", "A", "B"], index=ids)
        self.labels = ["A", "B"]

    def test_identical_models_have_zero_difference_in_every_draw(self):
        result = paired_group_bootstrap(
            self.truth, self.pred_b, self.pred_b.iloc[::-1],
            self.groups, self.labels, repetitions=20,
        )
        np.testing.assert_array_equal(result["replicates"], np.zeros(20))
        for key in ["observed_delta", "ci95_low", "ci95_high"]:
            self.assertEqual(result[key], 0.0)

    def test_draws_whole_groups_and_preserves_project_weights(self):
        result = paired_group_bootstrap(
            self.truth, self.truth, self.pred_b,
            self.groups.iloc[::-1], self.labels, repetitions=60, seed=42,
        )
        self.assertAlmostEqual(result["observed_delta"], 2 / 3)
        observed = np.unique(np.round(result["replicates"], 10))
        np.testing.assert_allclose(observed, [0, 2 / 3, 1])
