"""Helpers of prioritize_lr: background draw, permutation test, BH adjustment, weights, and the GPU backend's equality with the CPU"""
import numpy as np
import pandas as pd
import pytest

import hypercom
from hypercom import kernel_gpu
from hypercom import prioritize
from hypercom import score


def test_seeded_background_is_reproducible(fixture_steps):
    s = fixture_steps
    a = prioritize.generate_background_lrs(s["lrs"], s["metadata"], rng=np.random.default_rng(7))
    b = prioritize.generate_background_lrs(s["lrs"], s["metadata"], rng=np.random.default_rng(7))
    pd.testing.assert_frame_equal(a, b)
    genes = set(s["metadata"].loc[s["metadata"]["sample"].astype(str) == "gene", "cell"])
    assert set(a.iloc[:, 1:].to_numpy().ravel()) <= genes
    assert list(a.columns) == list(s["lrs"].columns)


def test_permutation_test():
    bg = np.array([0.1, 0.2, np.nan, 0.3, 0.4])
    assert prioritize.permutation_test(0.25, bg) == 0.5
    assert np.isnan(prioritize.permutation_test(np.nan, bg))
    assert np.isnan(prioritize.permutation_test(0.1, np.array([np.nan])))


def test_p_adjust_matches_r():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.04, 0.5, 0.0])
    want = np.array([0.03, 0.048, np.nan, 0.048, 0.048, 0.5, 0.0])
    assert np.array_equal(prioritize.p_adjust_bh(p), want, equal_nan=True)


@pytest.mark.parametrize("weights", [[], [-1], [1, 1.0], [np.inf], True, ["1"]])
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        prioritize.check_weights(weights)


def test_one_weight_as_number():
    assert prioritize.check_weights(0.5) == [0.5]


@pytest.mark.skipif(not kernel_gpu.gpu_available(), reason="needs CuPy and a CUDA GPU")
def test_gpu_equals_cpu(fixture_steps):
    s = fixture_steps
    layout = score.make_layout(s["inf_mat"], s["metadata"])
    grids = (["Thbs1", "Tgfb1", "Tgfb1", None], ["Sdc4", "Tgfbr1", "Tgfbr2", None])
    cpu = score.score_grids(s["inf_mat"], layout, *grids, threads=2, backend="cpu")
    gpu = score.score_grids(s["inf_mat"], layout, *grids, threads=2, backend="gpu")
    assert np.array_equal(cpu[0], gpu[0], equal_nan=True) and np.array_equal(cpu[1], gpu[1], equal_nan=True)
    args = (s["lrs"], s["adj"], s["inf_mat"], s["metadata"])
    kw = {"weights": [1, 0.5], "significance": True, "seed": 1, "exact_priority": True, "outdir": None, "threads": 2, "verbose": False}
    a = hypercom.prioritize_lr(*args, backend="cpu", **kw)
    b = hypercom.prioritize_lr(*args, backend="gpu", **kw)
    for w in a:
        pd.testing.assert_frame_equal(a[w], b[w])
