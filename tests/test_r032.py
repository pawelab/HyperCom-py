"""Scores, terms, screening bounds and priorities against R HyperCom 0.3.2, bit for bit: exact, default (screened real pairs) and
memory mode"""
import math
import os

import numpy as np
import pytest

import hypercom
from hypercom import kernel
from hypercom import score
from hypercom import screen
from hypercom import terms
from conftest import FIXTURE032, assert_same_priority, assert_same_scores, pair_of, read_dense, read_table, same_values

NAMES = ["network", "single", "complex", "triple", "same"]
GRIDS = (["Thbs1", "Tgfb1", "Tgfb1"], ["Sdc4", "Tgfbr1", "Tgfbr2"])


def prioritize(steps, **kwargs):
    s = steps
    return hypercom.prioritize_lr(s["lrs"], s["adj"], s["inf_mat"], s["metadata"], outdir=None, threads=2, backend="cpu", verbose=False,
                                  **kwargs)


def want_priority(prefix, weight):
    return read_table(os.path.join(FIXTURE032, f"{prefix}.{weight:g}.csv"))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mode", ["exact", "memory"])
def test_scores(fixture_steps, memory_gb, name, mode):
    ligand, receptors = pair_of(name)
    got = hypercom.score_hypercom(fixture_steps["inf_mat"], fixture_steps["metadata"], ligand, receptors, threads=2, backend="cpu",
                                  memory_gb=memory_gb if mode == "memory" else None)
    prefix = "memory_scores_" if mode == "memory" else "scores_"
    assert_same_scores(got, read_table(os.path.join(FIXTURE032, prefix + name + ".csv")))


def test_scores_on_r_inf_mat(fixture_steps):
    F, rows, _ = read_dense(os.path.join(FIXTURE032, "infMat"))
    for name in NAMES:
        ligand, receptors = pair_of(name)
        got = hypercom.score_hypercom(hypercom.DenseInfluence(F, rows), fixture_steps["metadata"], ligand, receptors, threads=2,
                                      backend="cpu")
        assert_same_scores(got, read_table(os.path.join(FIXTURE032, "scores_" + name + ".csv")))


@pytest.mark.parametrize("mode", ["exact", "memory"])
def test_priorities(fixture_steps, memory_gb, mode):
    mem = memory_gb if mode == "memory" else None
    got = prioritize(fixture_steps, weights=[1, 0.5, 0], memory_gb=mem)
    for w in [1, 0.5, 0]:
        assert_same_priority(got[w], want_priority("memory_priority" if mem else "priority", w))


def test_priority_one_group(fixture_inputs, fixture_steps):
    counts, metadata, lrdb = fixture_inputs
    s = dict(fixture_steps)
    s["metadata"] = hypercom.generate_metadata(s["inf_mat"], metadata, sample="sample", outfile=None)
    assert_same_priority(prioritize(s)[1], want_priority("priority_none", 1))


@pytest.mark.parametrize("prefix,kwargs", [("sig_exact", {"exact_priority": True}), ("sig_default", {}),
                                           ("sig_memory_default", {"memory": True}),
                                           ("sig_memory_exact", {"memory": True, "exact_priority": True})])
def test_significance(fixture_steps, background, memory_gb, prefix, kwargs):
    kwargs = dict(kwargs)
    mem = memory_gb if kwargs.pop("memory", False) else None
    got = prioritize(fixture_steps, weights=[1, 0.5], significance=True, background=background, memory_gb=mem, **kwargs)
    for w in [1, 0.5]:
        assert_same_priority(got[w], want_priority(prefix, w))


def run_inputs(steps, kern=None):
    return terms.RunInputs(steps["adj"], steps["inf_mat"], steps["metadata"], 2, kern or kernel.Kernel("exact", 0), "cpu")


@pytest.mark.parametrize("which", ["real", "background"])
def test_terms(fixture_steps, background, which):
    lrs = fixture_steps["lrs"] if which == "real" else background
    want = read_table(os.path.join(FIXTURE032, f"terms_{which}.csv"))
    got = terms.calculate_priority(lrs, run_inputs(fixture_steps))
    assert terms.lrs_keys(lrs) == want["key"].tolist()
    assert same_values(got, want.iloc[:, 1:].astype(float))


@pytest.mark.parametrize("which", ["real", "background", "memory_real"])
def test_term_bounds(fixture_steps, background, memory_gb, which):
    kern = kernel.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb) if which == "memory_real" else None
    lrs = background if which == "background" else fixture_steps["lrs"]
    got = terms.pair_terms(lrs, run_inputs(fixture_steps, kern), bounds=True)
    want = read_table(os.path.join(FIXTURE032, f"{'memory_' if kern else ''}bounds_{which.replace('memory_', '')}.csv"))
    assert same_values(got["lo"], want.iloc[:, 1:6].astype(float))
    assert same_values(got["hi"], want.iloc[:, 6:11].astype(float))
    exact = terms.calculate_priority(lrs, run_inputs(fixture_steps, kern))
    ok = ~np.isnan(exact) & ~np.isnan(got["lo"])
    assert np.all(got["lo"][ok] <= exact[ok]) and np.all(exact[ok] <= got["hi"][ok])


@pytest.mark.parametrize("mode", ["exact", "memory"])
def test_screen_grids(fixture_steps, memory_gb, mode):
    kern = kernel.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb if mode == "memory" else None)
    layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern)
    got = screen.screen_grids(fixture_steps["inf_mat"], layout, *GRIDS, threads=2)
    for k, v in got.items():
        want, _, _ = read_dense(os.path.join(FIXTURE032, ("memory_" if mode == "memory" else "") + "screen_" + k))
        assert same_values(v, want), k


def test_memory_tiles(fixture_steps, memory_gb):
    from hypercom import f2
    kern = kernel.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    assert kern.type == "memory"
    lam = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern).lam
    assert np.array_equal(lam.bytes, np.fromfile(os.path.join(FIXTURE032, "lambda_bytes.bin"), dtype=np.uint8))
    assert np.array_equal(lam.base, np.fromfile(os.path.join(FIXTURE032, "lambda_base.f64"), dtype="<i8"))
    assert np.array_equal(lam.toff, np.fromfile(os.path.join(FIXTURE032, "lambda_toff.f64"), dtype="<f8").astype(np.int64))


def test_purity_sum_as_r():
    """Purity sums the Gini products correctly rounded, as R's long double sum (cells spread evenly over 6, 11, 15 or 19 groups: R's
    purity 0, a double sum's ~1e-16)"""
    for k in range(2, 21):
        for m in (1, 3, 7):
            groups = np.array([f"g{i}" for i in range(k)] * m, dtype=object)
            p = np.full(k, 1 / k)
            want = max(0.0, (1 - 1 / k) - math.fsum((p * (1 - p)).tolist()))
            assert terms.group_purity(groups, 1 - 1 / k) == want, (k, m)
            if k in (6, 11, 15, 19):
                assert want == 0.0
