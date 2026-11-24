"""Prueba de integración de fase 1 con Excel sintéticos temporales."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import PROJECT_COLUMNS


class Phase1IntegrationTests(unittest.TestCase):
    def test_preparation_and_manifest_validation(self):
        repo_root = Path(__file__).resolve().parents[1]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            # El código se copia para ejecutar desde una raíz aislada.
            shutil.copytree(
                repo_root / "src",
                root / "src",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

            raw = root / "data" / "raw"
            raw.mkdir(parents=True)

            taxonomy = pd.DataFrame(
                [
                    ("/Área A", "Área A", 10, "/10"),
                    ("/Área A/Tema A1", "Tema A1", 11, "/10/11"),
                    ("/Área A/Tema A1/Subtema", "Subtema", 111, "/10/11/111"),
                ],
                columns=["full_path", "title", "code", "full_code"],
            )

            rows = []
            for project_id, codes in [
                (1, "[11]"),
                (2, "[10, 111]"),
                (3, "[999]"),
            ]:
                row = dict.fromkeys(PROJECT_COLUMNS)
                row["projectID"] = project_id
                row["summary"] = f"Resumen sintético {project_id}"
                row["euroSciVocCode"] = codes
                rows.append(row)

            projects = pd.DataFrame(rows, columns=PROJECT_COLUMNS)

            projects.to_excel(raw / "projects.xlsx", index=False)
            taxonomy.to_excel(raw / "SciVocCodes.xlsx", index=False)

            config = {
                "seed": 42,
                "phase": 1,
                "mode": "synthetic",
                "paths": {
                    "projects": "data/raw/projects.xlsx",
                    "scivoc": "data/raw/SciVocCodes.xlsx",
                    "processed": "data/processed",
                    "tables": "results/tables",
                    "runs": "results/runs",
                },
                "labels": {
                    "rule": "first_valid_level2",
                    "version": "synthetic_v1",
                    "audit_rule": "first_code_only",
                },
                "summary_short_max_words": 3,
            }

            (root / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            def run_module(module):
                return subprocess.run(
                    [sys.executable, "-m", module],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

            preparation = run_module("src.phase1")
            self.assertEqual(
                preparation.returncode, 0, preparation.stdout + preparation.stderr
            )

            reading = run_module("src.load_prepared")
            self.assertEqual(reading.returncode, 0, reading.stdout + reading.stderr)
            self.assertIn("Tabla verificada: 2 proyectos.", reading.stdout)

            processed = root / "data" / "processed"
            prepared = pd.read_json(processed / "prepared.json", orient="table")

            self.assertEqual(prepared["projectID"].tolist(), [1, 2])
            self.assertEqual(prepared["label_code_l2"].tolist(), ["11", "11"])
            self.assertEqual(
                prepared["selected_euroscivoc_code"].tolist(), ["11", "111"]
            )
            self.assertEqual(prepared["all_label_codes_l2"].tolist(), [["11"], ["11"]])

            comparison = pd.read_csv(
                processed / "label_rule_comparison.csv"
            )
            self.assertEqual(comparison["recovered"].tolist(), [False, True, False])

            # Alterar solo la copia temporal de un mapa debe invalidar su lectura.
            class_map = processed / "class_maps.json"
            with class_map.open("a", encoding="utf-8") as file:
                file.write("\n")

            rejected = run_module("src.load_prepared")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("class_maps.json", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
