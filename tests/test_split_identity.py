"""Pruebas de la huella canónica de particiones."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.check_split_identity import COLUMNS, canonical_sha256


class SplitIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

        self.rows = [
            ["2", "hash_b", "val", "10", "11"],
            ["1", "hash_a", "train", "20", "21"],
        ]

    def write_csv(self, name, rows, line_ending):
        path = self.root / name

        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator=line_ending)
            writer.writerow(COLUMNS)
            writer.writerows(rows)

        return path

    def test_order_and_line_endings_do_not_change_hash(self):
        first = self.write_csv("first.csv", self.rows, "\n")
        second = self.write_csv("second.csv", list(reversed(self.rows)), "\r\n")

        first_hash, first_count = canonical_sha256(first)
        second_hash, second_count = canonical_sha256(second)

        self.assertEqual(first_hash, second_hash)
        self.assertEqual(first_count, 2)
        self.assertEqual(second_count, 2)

    def test_changed_split_changes_hash(self):
        first = self.write_csv("first.csv", self.rows, "\n")

        changed_rows = [row.copy() for row in self.rows]
        changed_rows[0][2] = "test"
        changed = self.write_csv("changed.csv", changed_rows, "\n")

        self.assertNotEqual(
            canonical_sha256(first)[0],
            canonical_sha256(changed)[0],
        )

    def test_duplicate_ids_are_rejected(self):
        duplicate_rows = self.rows + [self.rows[0].copy()]
        path = self.write_csv("duplicates.csv", duplicate_rows, "\n")

        with self.assertRaisesRegex(ValueError, "duplicados"):
            canonical_sha256(path)


if __name__ == "__main__":
    unittest.main()
