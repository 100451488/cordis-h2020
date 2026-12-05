"""Casos de revisión del cálculo de métricas y los lotes de MLP."""

import unittest

import numpy as np
import torch
from torch import nn
from unittest.mock import patch

from src import models


class MLPReviewTests(unittest.TestCase):
    def test_macro_f1_includes_all_output_classes(self):
        class FixedModel(nn.Module):
            def forward(self, x):
                return torch.tensor([[5.0, 0.0, 0.0]]).repeat(len(x), 1)

        X = np.zeros((4, 2), dtype=np.float32)
        y = np.zeros(4, dtype=np.int64)

        result = models.evaluate_mlp(
            FixedModel(), X, y, nn.CrossEntropyLoss(), device="cpu"
        )

        # Tres clases posibles. La primera tiene F1=1 y las otras F1=0.
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_training_processes_final_single_project(self):
        seen = []
        original = models.TabularMLP

        class RecordingMLP(original):
            def forward(self, x):
                if self.training:
                    seen.append(len(x))
                return super().forward(x)

        X = np.arange(10, dtype=np.float32).reshape(5, 2)
        y = np.array([0, 1, 0, 1, 0], dtype=np.int64)

        with patch.object(models, "TabularMLP", RecordingMLP):
            models.train_mlp(
                X, y, X, y,
                num_classes=2,
                hidden_dims=(4,),
                batch_size=2,
                epochs=1,
                device="cpu",
            )

        self.assertEqual(sum(seen), len(X))


if __name__ == "__main__":
    unittest.main()
