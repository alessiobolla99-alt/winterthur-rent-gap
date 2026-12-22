"""Reproduce every result: run the notebooks 02 to 07 in order, each in a new Python kernel.

    python run_all.py

Each notebook is saved back with its fresh output. Together they take about four minutes.
The raw data are in data/raw already; code/01_get_data.py fetches missing ones.
Works the same on Linux (Nuvolos), macOS and Windows, as it needs no shell.
"""

import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = ["02_clean", "03_explore", "04_models", "05_evaluate", "06_robustness", "07_gp"]
CODE = Path(__file__).resolve().parent / "code"

started = time.time()
for name in NOTEBOOKS:
    path = CODE / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    lap = time.time()
    print(f"{name} ...", end=" ", flush=True)
    # The notebooks import helpers.py from code/, so they run with code/ as working folder.
    NotebookClient(notebook, timeout=1800, resources={"metadata": {"path": str(CODE)}}).execute()
    nbformat.write(notebook, path)
    print(f"done in {time.time() - lap:.0f} s")
print(f"{len(NOTEBOOKS)} notebooks, {(time.time() - started) / 60:.1f} minutes in all. "
      "Output: figures/, results/ (with results/tables/), data/processed/.")
