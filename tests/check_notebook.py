"""Ejecuta el notebook de fase 1 con el Python activo, sin guardar salidas."""

import json
import os
import sys
import tempfile
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parents[1]
    notebook_path = repo_root / "notebooks" / "01_datos.ipynb"

    with tempfile.TemporaryDirectory() as temp_dir:
        kernel_dir = Path(temp_dir) / "kernels" / "cordis-check"
        kernel_dir.mkdir(parents=True)

        kernel_spec = {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "CORDIS - comprobación temporal",
            "language": "python",
        }

        (kernel_dir / "kernel.json").write_text(
            json.dumps(kernel_spec, indent=2),
            encoding="utf-8",
        )

        previous_path = os.environ.get("JUPYTER_PATH", "")
        os.environ["JUPYTER_PATH"] = (
            temp_dir + os.pathsep + previous_path if previous_path else temp_dir
        )

        import nbformat
        from nbclient import NotebookClient

        notebook = nbformat.read(notebook_path, as_version=4)
        nbformat.validate(notebook)

        # La celda de control existe solo durante esta ejecución.
        check_cell = nbformat.v4.new_code_cell(
            "import sys\n"
            f"assert sys.executable == {sys.executable!r}, "
            "'El kernel no usa el Python esperado'"
        )
        notebook.cells.insert(0, check_cell)

        client = NotebookClient(
            notebook,
            kernel_name="cordis-check",
            timeout=300,
            resources={"metadata": {"path": str(repo_root)}},
        )

        client.execute()

        code_cells = sum(
            cell.cell_type == "code" for cell in notebook.cells
        ) - 1

        print("Python del entorno activo:", sys.executable)
        print("Celdas originales ejecutadas:", code_cells)
        print("Notebook ejecutado sin errores; salidas no guardadas.")


if __name__ == "__main__":
    main()
