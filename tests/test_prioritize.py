"""Priorities and p-values against the R package's fixture: priorities within PRIORITY_RTOL, p equal with R's background pairs"""
import os

import numpy as np
import pandas as pd
import pytest

import hypercom
from hypercom import prioritize
from conftest import FIXTURE, PRIORITY_RTOL, max_rel, read_table


def check_priority(got, want):
    assert len(got) == len(want)
    g = got.set_index("interaction")
    w = want.set_index("interaction").loc[g.index]
    assert max_rel(g["priority"], w["priority"].astype(float)) <= PRIORITY_RTOL
    gp = got["priority"].to_numpy()
    wp = want["priority"].astype(float).to_numpy()
    same_order = got["interaction"].to_numpy() == want["interaction"].to_numpy()
    near_tie = np.zeros(len(gp), dtype=bool)
    near_tie[:-1] |= np.isclose(wp[:-1], wp[1:], rtol=PRIORITY_RTOL, atol=0)
    near_tie[1:] |= near_tie[:-1]
    assert np.all(same_order | near_tie | np.isnan(wp))


def test_priority_weights(fixture_steps):
    s = fixture_steps
    got = hypercom.prioritize_lr(s["lrs"], s["adj"], s["infMat"], s["metadata"], weights=[1, 0.5, 0], outdir=None, threads=2,
                                 backend="cpu", verbose=False)
    for w in ["1", "0.5", "0"]:
        check_priority(got[w], read_table(os.path.join(FIXTURE, f"priority.{w}.csv")))


def test_priority_one_group(fixture_inputs, fixture_steps):
    counts, metadata, lrdb = fixture_inputs
    s = fixture_steps
    meta_none = hypercom.generate_metadata(s["infMat"], metadata, sample="sample", outfile=None)
    got = hypercom.prioritize_lr(s["lrs"], s["adj"], s["infMat"], meta_none, outdir=None, threads=2, backend="cpu", verbose=False)
    check_priority(got["1"], read_table(os.path.join(FIXTURE, "priority_none.1.csv")))


def test_p_values_with_r_background(fixture_steps):
    s = fixture_steps
    background = read_table(os.path.join(FIXTURE, "background_seed1.csv"))
    got = hypercom.prioritize_lr(s["lrs"], s["adj"], s["infMat"], s["metadata"], significance=True, background=background,
                                 outdir=None, threads=2, backend="cpu", verbose=False)["1"]
    want = read_table(os.path.join(FIXTURE, "priority_sig.1.csv"))
    check_priority(got, want)
    g = got.set_index("interaction")
    w = want.set_index("interaction").loc[g.index]
    assert np.array_equal(g["p"].to_numpy(), w["p"].astype(float).to_numpy(), equal_nan=True)
    assert max_rel(g["p_adj"], w["p.adj"].astype(float)) <= 1e-14


def test_seeded_background_is_reproducible(fixture_steps):
    s = fixture_steps
    a = prioritize.generate_background_lrs(s["lrs"], s["metadata"], rng=np.random.default_rng(7))
    b = prioritize.generate_background_lrs(s["lrs"], s["metadata"], rng=np.random.default_rng(7))
    pd.testing.assert_frame_equal(a, b)
    genes = set(s["metadata"].loc[s["metadata"]["sample"] == "gene", "cell"])
    assert set(a.iloc[:, 1:].to_numpy().ravel()) <= genes


def test_p_adjust_matches_r():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.04, 0.5, 0.0])
    want = np.array([0.03, 0.048, np.nan, 0.048, 0.048, 0.5, 0.0])
    assert np.array_equal(prioritize.p_adjust_bh(p), want, equal_nan=True)


@pytest.mark.parametrize("weights", [[], [-1], [1, 1.0], [np.inf]])
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        prioritize.check_weights(weights)
