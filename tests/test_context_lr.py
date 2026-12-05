import unittest

import numpy as np
import torch

from src.context_lr import (
    extract_frozen_embeddings,
    masked_mean_pooling,
    prepare_features,
)


class _DummyTokenizer:
    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_special_tokens_mask=True,
        return_tensors="pt",
    ):
        batch = len(texts)
        # [CLS]=101, tok1, tok2, [SEP]=102
        input_ids = torch.tensor([[101, 10, 20, 102]] * batch, dtype=torch.long)
        attention_mask = torch.tensor([[1, 1, 1, 1]] * batch, dtype=torch.long)
        special_mask = torch.tensor([[1, 0, 0, 1]] * batch, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "special_tokens_mask": special_mask,
        }


class _DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3)

    def forward(self, input_ids, attention_mask):
        # Tokens especiales tienen valor 100.0; tokens reales tienen valor 2.0.
        hidden = torch.zeros((input_ids.shape[0], 4, 3), dtype=torch.float32)
        hidden[:, 0, :] = 100.0
        hidden[:, 1, :] = 2.0
        hidden[:, 2, :] = 4.0
        hidden[:, 3, :] = 100.0
        return type("Out", (), {"last_hidden_state": hidden})()


class ContextLRTests(unittest.TestCase):
    def test_masked_mean_pooling_excludes_special_tokens_and_padding(self):
        hidden = torch.tensor(
            [[[100.0, 100.0], [2.0, 4.0], [6.0, 8.0], [999.0, 999.0], [500.0, 500.0]]]
        )
        attn = torch.tensor([[1, 1, 1, 1, 0]])
        special = torch.tensor([[1, 0, 0, 1, 1]])
        pooled = masked_mean_pooling(hidden, attn, special)
        np.testing.assert_allclose(pooled.numpy(), np.array([[4.0, 6.0]], dtype=np.float32))

    def test_extract_frozen_embeddings_freezes_model_and_excludes_specials(self):
        model = _DummyModel()
        tok = _DummyTokenizer()
        emb = extract_frozen_embeddings(
            ["a", "b"], tok, model, max_length=16, batch_size=2, device="cpu"
        )
        self.assertEqual(emb.shape, (2, 3))
        np.testing.assert_allclose(emb, np.array([[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]], dtype=np.float32))
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_prepare_features_fits_scaler_only_on_train(self):
        X_tr = np.array([[0.0, 0.0], [2.0, 2.0]], dtype=np.float32)
        X_va = np.array([[100.0, 100.0]], dtype=np.float32)
        X_tr_s, X_va_s = prepare_features(X_tr, X_va, "standard")
        # Media de train = 1.0, std = 1.0 -> train debe quedar [-1, 1], val = 99.0.
        np.testing.assert_allclose(X_tr_s, np.array([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32))
        np.testing.assert_allclose(X_va_s, np.array([[99.0, 99.0]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
