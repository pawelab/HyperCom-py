"""The tutorial notebook (docs/tutorial.ipynb) runs from top to bottom and ranks the same top pair as its saved outputs; skipped
without nbclient, ipykernel or matplotlib (pip install ".[test,scanpy]")"""
import os

import pytest

NOTEBOOK = os.path.join(os.path.dirname(__file__), "..", "docs", "tutorial.ipynb")


def cell_text(nb, cell_id):
    cell = next(c for c in nb.cells if c.get("id") == cell_id)
    return "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream")


def test_tutorial_runs(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    saved = nbformat.read(NOTEBOOK, as_version=4)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()

    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert errors == []
    assert (tmp_path / "overview" / "6.priority" / "priority.1.csv").exists()
    top_pair = cell_text(saved, "cell-14")
    assert top_pair != "" and cell_text(nb, "cell-14") == top_pair
