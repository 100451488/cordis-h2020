import unittest

import numpy as np
import pandas as pd

from src.infer_context_test import fit_and_predict_context_models


class ContextInferenceTests(unittest.TestCase):
    def test_fit_and_predict_context_models_l1_and_l2_alignment(self):
        rng = np.random.default_rng(42)
        n_train, n_eval, dim = 40, 12, 16
        X_train = rng.normal(size=(n_train, dim)).astype(np.float32)
        X_eval = rng.normal(size=(n_eval, dim)).astype(np.float32)

        train_df = pd.DataFrame(
            {
                "projectID": [f"tr_{i}" for i in range(n_train)],
                "label_code_l1": ["21" if i % 2 == 0 else "23" for i in range(n_train)],
                "label_code_l2": [f"c{i % 4}" for i in range(n_train)],
            }
        )
        eval_df = pd.DataFrame(
            {
                "projectID": [f"ev_{i}" for i in range(n_eval)],
                "label_code_l1": ["21" if i % 2 == 0 else "23" for i in range(n_eval)],
                "label_code_l2": [f"c{i % 4}" for i in range(n_eval)],
            }
        )

        res = fit_and_predict_context_models(X_train, train_df, X_eval, eval_df, verbose=False)
        self.assertEqual(set(res.keys()), {"context_lr_l2", "context_lr_l1"})
        for name, col in [("context_lr_l2", "pred_label_code_l2"), ("context_lr_l1", "pred_label_code_l1")]:
            df_pred = res[name]["predictions"]
            self.assertEqual(list(df_pred.columns), ["projectID", col])
            self.assertEqual(df_pred["projectID"].tolist(), eval_df["projectID"].tolist())


if __name__ == "__main__":
    unittest.main()
