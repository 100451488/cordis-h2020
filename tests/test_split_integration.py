# testigo_tabla_existente
"""Prueba completa de particiones con Excel sintéticos temporales."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import PROJECT_COLUMNS


class SplitIntegrationTests(unittest.TestCase):
    def test_create_load_and_reject_changed_assignment(self):
        repo_root = Path(__file__).resolve().parents[1]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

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
                    ("/Área A/Tema A", "Tema A", 11, "/10/11"),
                    ("/Área B", "Área B", 20, "/20"),
                    ("/Área B/Tema B", "Tema B", 21, "/20/21"),
                ],
                columns=["full_path", "title", "code", "full_code"],
            )

            rows = []

            for project_id in range(1, 61):
                row = dict.fromkeys(PROJECT_COLUMNS)
                row["projectID"] = project_id
                row["summary"] = f"Resumen sintético {project_id}"
                row["euroSciVocCode"] = "[11]" if project_id <= 30 else "[21]"
                rows.append(row)

            # Dos proyectos con el mismo texto y distintas categorías.
            rows[0]["summary"] = "Texto compartido"
            rows[30]["summary"] = "  Texto   compartido  "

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
                "planned_not_implemented": {
                    "split": {
                        "train": 0.70,
                        "val": 0.15,
                        "test": 0.15,
                        "duplicate_policy": "keep_normalized_summary_groups_together",
                    }
                },
            }

            (root / "config.json").write_text(
                json.dumps(config, indent=2),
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

            for module in ["src.phase1", "src.create_splits", "src.load_splits"]:
                result = run_module(module)
                self.assertEqual(
                    result.returncode,
                    0,
                    result.stdout + result.stderr,
                )

            assignment_path = root / "data" / "splits" / "assignments.csv"
            assignment = pd.read_csv(
                assignment_path,
                dtype={"projectID": "string", "summary_group": "string"},
            )

            self.assertEqual(len(assignment), 60)
            self.assertEqual(assignment["projectID"].nunique(), 60)
            self.assertEqual(
                assignment.groupby("summary_group")["split"].nunique().max(),
                1,
            )

            shared = assignment.loc[assignment["projectID"].isin(["1", "31"])]
            self.assertEqual(len(shared), 2)
            self.assertEqual(shared["split"].nunique(), 1)

            # Una segunda creación no debe sobrescribir la división existente.
            original_hash = hashlib.sha256(assignment_path.read_bytes()).hexdigest()
            second_creation = run_module("src.create_splits")
            self.assertNotEqual(second_creation.returncode, 0)
            self.assertIn("no se ha sobrescrito", second_creation.stderr)
            self.assertEqual(
                hashlib.sha256(assignment_path.read_bytes()).hexdigest(),
                original_hash,
            )

            # Simular un clon con la tabla agregada ya presente.
            support_path = root / "results" / "tables" / "class_support_by_split.csv"
            support_hash = hashlib.sha256(support_path.read_bytes()).hexdigest()

            shutil.move(root / "data" / "splits", root / "first_splits")

            with_existing_support = run_module("src.create_splits")
            self.assertEqual(
                with_existing_support.returncode,
                0,
                with_existing_support.stdout + with_existing_support.stderr,
            )
            self.assertEqual(
                hashlib.sha256(support_path.read_bytes()).hexdigest(),
                support_hash,
            )
            self.assertEqual(
                hashlib.sha256(assignment_path.read_bytes()).hexdigest(),
                original_hash,
            )

            reread = run_module("src.load_splits")
            self.assertEqual(reread.returncode, 0, reread.stdout + reread.stderr)

            # Alterar solo el archivo temporal debe hacer fallar el lector.
            with assignment_path.open("a", encoding="utf-8") as file:
                file.write("\n")

            rejected = run_module("src.load_splits")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("assignments.csv", rejected.stderr)

            # Una tabla de soporte incorrecta debe impedir una nueva creación.
            shutil.move(root / "data" / "splits", root / "second_splits")

            support = pd.read_csv(support_path)
            support.loc[0, "train"] += 1
            support.to_csv(support_path, index=False)
            changed_support_hash = hashlib.sha256(support_path.read_bytes()).hexdigest()

            rejected_support = run_module("src.create_splits")
            self.assertNotEqual(rejected_support.returncode, 0)
            self.assertIn(
                "tabla de soporte existente no coincide",
                rejected_support.stderr,
            )
            self.assertEqual(
                hashlib.sha256(support_path.read_bytes()).hexdigest(),
                changed_support_hash,
            )
            self.assertFalse((root / "data" / "splits" / "assignments.csv").exists())


if __name__ == "__main__":
    unittest.main()
