"""GPU backend: the same scores and priorities as the CPU, bit for bit (skipped without CuPy and a CUDA GPU)"""
import os

import numpy as np
import pytest

import hypercom
from hypercom import kernel_gpu
from hypercom import score
from conftest import FIXTURE, read_table

pytestmark = pytest.mark.skipif(not kernel_gpu.gpu_available(), reason="needs CuPy and a CUDA GPU")


def test_gpu_scores_equal_cpu(fixture_steps):
    infMat = fixture_steps["infMat"]
    ligands = ["Thbs1", "Tgfb1", "Tgfb1", None]
    receptors = ["Sdc4", "Tgfbr1", "Tgfbr2", None]
    cpu = score.score_grids(infMat, score.make_layout(infMat, fixture_steps["metadata"]), ligands, receptors, threads=2, backend="cpu")
    gpu = score.score_grids(infMat, score.make_layout(infMat, fixture_steps["metadata"]), ligands, receptors, threads=2, backend="gpu")
    assert np.array_equal(cpu[0], gpu[0], equal_nan=True)
    assert np.array_equal(cpu[1], gpu[1], equal_nan=True)


def test_gpu_priorities_equal_cpu(fixture_steps):
    s = fixture_steps
    background = read_table(os.path.join(FIXTURE, "background_seed1.csv"))
    args = (s["lrs"], s["adj"], s["infMat"], s["metadata"])
    cpu = hypercom.prioritize_lr(*args, weights=[1, 0.5], significance=True, background=background, outdir=None, threads=2,
                                 backend="cpu", verbose=False)
    gpu = hypercom.prioritize_lr(*args, weights=[1, 0.5], significance=True, background=background, outdir=None, threads=2,
                                 backend="gpu", verbose=False)
    for w in ["1", "0.5"]:
        assert cpu[w]["interaction"].tolist() == gpu[w]["interaction"].tolist()
        assert np.array_equal(cpu[w]["priority"].to_numpy(), gpu[w]["priority"].to_numpy(), equal_nan=True)
        assert np.array_equal(cpu[w]["p"].to_numpy(), gpu[w]["p"].to_numpy(), equal_nan=True)
