"""Cell scores against the R package's fixture: sender / receiver within SCORE_ATOL, HyperCom score by rank correlation"""
import os

import numpy as np
import pytest
import scipy.stats

import hypercom
from hypercom import kernel_cpu
from hypercom import score
from conftest import FIXTURE, INFMAT_RTOL, SCORE_ATOL, max_abs, max_rel, read_dense, read_names, read_table

PAIRS = {"network": (None, None), "single": ("Thbs1", ["Sdc4"]), "complex": ("Tgfb1", ["Tgfbr1", "Tgfbr2"]),
         "triple": ("Tgfb1", ["Acvr1", "Tgfbr1", "Tgfbr2"])}


def pair_of(name):
    if name == "same":
        same = read_names(os.path.join(FIXTURE, "same_pair.txt"))
        return str(same[0]), [str(same[1])]
    return PAIRS[name]


def compare_scores(got, want):
    want = want.loc[got.index]
    for col in ["sender", "receiver", "dif", "avg", "max"]:
        assert max_abs(got[col], want[col].astype(float)) <= SCORE_ATOL, col
    rho = scipy.stats.spearmanr(got["hypercom"], want["hypercom"].astype(float)).statistic
    assert rho >= 0.9999 or np.allclose(got["hypercom"], want["hypercom"].astype(float), atol=SCORE_ATOL)


@pytest.mark.parametrize("name", ["network", "single", "complex", "triple", "same"])
def test_scores_vs_r_woodbury(fixture_steps, name):
    want = read_table(os.path.join(FIXTURE, f"woodbury_scores_{name}.csv")).set_index("cell")
    ligand, receptors = pair_of(name)
    got = hypercom.score_hypercom(fixture_steps["infMat"], fixture_steps["metadata"], ligand=ligand, receptors=receptors,
                                  threads=2, backend="cpu").set_index("cell")
    compare_scores(got, want)


@pytest.mark.parametrize("name", ["network", "single", "complex", "triple", "same"])
def test_kernel_vs_handwritten_on_handwritten_infmat(fixture_steps, name):
    F, rows, cols = read_dense(os.path.join(FIXTURE, "infMat"))
    want = read_table(os.path.join(FIXTURE, f"scores_{name}.csv")).set_index("cell")
    ligand, receptors = pair_of(name)
    got = hypercom.score_hypercom(hypercom.DenseInfluence(F, rows), fixture_steps["metadata"], ligand=ligand, receptors=receptors,
                                  threads=2, backend="cpu").set_index("cell")
    want = want.loc[got.index]
    assert max_abs(got["sender"], want["sender"].astype(float)) <= 1e-15
    assert max_abs(got["receiver"], want["receiver"].astype(float)) <= 1e-15


def test_woodbury_ties_as_r(fixture_steps):
    want, rows, cols = read_dense(os.path.join(FIXTURE, "infMat_woodbury"))
    got = fixture_steps["infMat"].to_dense()
    assert max_rel(got, want) <= INFMAT_RTOL
    assert len(np.unique(got)) == len(np.unique(want))


def test_thread_invariance(fixture_steps):
    infMat = fixture_steps["infMat"]
    layout = score.make_layout(infMat, fixture_steps["metadata"])
    ligands = ["Thbs1", "Tgfb1", "Tgfb1", None]
    receptors = ["Sdc4", "Tgfbr1", "Tgfbr2", None]
    one = score.score_grids(infMat, layout, ligands, receptors, threads=1)
    for threads in [2, 4]:
        many = score.score_grids(infMat, layout, ligands, receptors, threads=threads)
        assert np.array_equal(one[0], many[0], equal_nan=True)
        assert np.array_equal(one[1], many[1], equal_nan=True)


def test_big_grid_path_matches(fixture_steps, monkeypatch):
    infMat = fixture_steps["infMat"]
    layout = score.make_layout(infMat, fixture_steps["metadata"])
    small = score.score_grids(infMat, layout, ["Thbs1", "Tgfb1"], ["Sdc4", "Tgfbr2"], threads=4)
    monkeypatch.setattr(kernel_cpu, "BIG_GRID", 1)
    big = score.score_grids(infMat, layout, ["Thbs1", "Tgfb1"], ["Sdc4", "Tgfbr2"], threads=4)
    assert np.array_equal(small[0], big[0], equal_nan=True)
    assert np.array_equal(small[1], big[1], equal_nan=True)


def brute_force(values):
    valid = ~np.isnan(values)
    v = values[valid]
    ranks = np.searchsorted(np.sort(v), v, side="left").astype(np.float64)
    pr = np.full(values.shape, np.nan)
    pr[valid] = ranks / (len(v) - 1)

    return pr


def test_kernel_against_brute_force():
    rng = np.random.default_rng(3)
    sizes = np.array([7, 1, 12, 5])
    blocks = []
    for m in sizes:
        F = rng.choice([0.0, 0.25, 0.5, 1.0, np.inf, np.nan, 2.0, 3.0], size=(m, m))
        blocks.append(F)
    flat = np.concatenate([B.ravel() for B in blocks])
    layout = score.GridLayout(np.arange(sizes.sum()).astype(str), np.arange(sizes.sum()), np.repeat(np.arange(4), sizes), flat, sizes)
    a = rng.choice([0.0, 1.0, 2.0, 0.5], size=sizes.sum())
    b = rng.choice([0.0, 1.0, 3.0, 0.5], size=sizes.sum())
    for net in [False, True]:
        sender, receiver = kernel_cpu.rank_grid(layout, a, b, net, threads=1)
        qs = []
        for s, F in enumerate(blocks):
            st = layout.starts[s]
            m = sizes[s]
            with np.errstate(all="ignore"):
                Q = F.copy() if net else (a[st:st + m, None] * b[None, st:st + m]) / F
            Q[np.eye(m, dtype=bool)] = np.nan
            Q[Q == 0] = np.nan
            qs.append(Q)
        pr = brute_force(np.concatenate([Q.ravel() for Q in qs]))
        off = 0
        want_s = []
        want_r = []
        for s, Q in enumerate(qs):
            m = sizes[s]
            P = pr[off:off + m * m].reshape(m, m)
            off += m * m
            with np.errstate(all="ignore"):
                want_s.extend(np.nanmean(P, axis=1) if m > 1 else [np.nan])
                want_r.extend(np.nanmean(P, axis=0) if m > 1 else [np.nan])
        assert max_abs(sender, want_s) <= 1e-15
        assert max_abs(receiver, want_r) <= 1e-15


@pytest.mark.parametrize("seed", [1, 2])
def test_parallel_sort_on_ties(seed):
    rng = np.random.default_rng(seed)
    sizes = np.array([300, 1, 180, 90])
    total = int(np.sum(sizes ** 2))
    flat = rng.choice([0.0, 0.25, 0.5, 1.0, np.inf, np.nan, 2.0, 3.0, 1e-300, 1e300], size=total)
    smooth = rng.random(total) < 0.4
    flat[smooth] = rng.lognormal(size=int(smooth.sum()))
    layout = score.GridLayout(np.arange(sizes.sum()).astype(str), np.arange(sizes.sum()), np.repeat(np.arange(4), sizes), flat, sizes)
    a = rng.choice([0.0, 1.0, 2.0, 0.5, 3.0], size=sizes.sum())
    b = rng.choice([0.0, 1.0, 3.0, 0.5, 7.0], size=sizes.sum())
    for net in [False, True]:
        one = kernel_cpu.rank_grid(layout, a, b, net, threads=1)
        many = kernel_cpu.rank_grid(layout, a, b, net, threads=4)
        assert np.array_equal(one[0], many[0], equal_nan=True)
        assert np.array_equal(one[1], many[1], equal_nan=True)
