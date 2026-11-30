"""Comprueba las particiones enviadas al preprocesamiento."""

import sys
import unittest
from unittest.mock import patch

import pandas as pd

from src import preprocessing, tfidf_lr


class StopAfterCheckingTokens(Exception):
    pass


class PreprocessingPartitionTests(unittest.TestCase):
    def setUp(self):
        self.projects = pd.DataFrame({
            "projectID": [1, 2, 3],
            "summary": ["texto train", "texto val", "texto test"],
            "split": ["train", "val", "test"],
        })

    def check_tokenizer_input(self, project_ids, summaries, *args, **kwargs):
        self.assertEqual(list(project_ids), ["1", "2"])
        self.assertEqual(list(summaries), ["texto train", "texto val"])
        raise StopAfterCheckingTokens

    def test_preprocessing_main_uses_train_and_val(self):
        with patch("src.load_splits.load_splits", return_value=self.projects), \
             patch("src.preprocessing.build_or_load_tokens",
                   side_effect=self.check_tokenizer_input) as tokenizer:
            with self.assertRaises(StopAfterCheckingTokens):
                preprocessing.main()
            tokenizer.assert_called_once()

    def test_tfidf_main_uses_train_and_val(self):
        with patch("src.load_splits.load_splits", return_value=self.projects), \
             patch("src.preprocessing.build_or_load_tokens",
                   side_effect=self.check_tokenizer_input) as tokenizer, \
             patch.object(sys, "argv", ["src.tfidf_lr", "--quick"]):
            with self.assertRaises(StopAfterCheckingTokens):
                tfidf_lr.main()
            tokenizer.assert_called_once()
