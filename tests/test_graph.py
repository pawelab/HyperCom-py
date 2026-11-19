"""Steps 0-5 against the R package's fixture (handwritten b999a01): equal, or the influence matrix within INFMAT_RTOL"""
import os

import numpy as np
import pandas as pd
import pytest

import hypercom
from conftest import FIXTURE, INFMAT_RTOL, max_rel, read_dense, read_sparse, read_table


def test_filter_counts(fixture_steps):
    M, cells, genes = read_sparse(os.path.join(FIXTURE, "counts"))
    got = fixture_steps["counts"]
    assert list(got.obs_names) == list(cells)
    assert list(got.var_names) == list(genes)
    assert np.array_equal(got.X.toarray(), M.toarray())


def test_lrs(fixture_steps):
    want = read_table(os.path.join(FIXTURE, "lrs.csv"))
    got = fixture_steps["lrs"]
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)


def test_hyperedges(fixture_steps):
    want = read_table(os.path.join(FIXTURE, "hyperedges.csv"))
    got = fixture_steps["hyperedges"]
    assert list(got["edge"]) == list(want["edge"])
    assert list(got["node"]) == list(want["node"])


def test_adjacency(fixture_steps):
    M, rows, cols = read_sparse(os.path.join(FIXTURE, "adj"))
    want = M.toarray()
    want = np.triu(want) + np.triu(want, 1).T
    adj = fixture_steps["adj"]
    assert list(adj.nodes) == list(rows)
    assert np.array_equal(adj.to_dense(), want)


@pytest.mark.parametrize("method", ["woodbury", "chol", "lu"])
def test_infmat(fixture_steps, method):
    want, rows, cols = read_dense(os.path.join(FIXTURE, "infMat"))
    got = hypercom.generate_infMat(fixture_steps["adj"], method=method, outfile=None)
    assert list(got.nodes) == list(rows)
    assert max_rel(got.to_dense(), want) <= INFMAT_RTOL


def test_infmat_restart(fixture_steps):
    want, rows, cols = read_dense(os.path.join(FIXTURE, "infMat_r03"))
    got = hypercom.generate_infMat(fixture_steps["adj"], r=0.3, outfile=None)
    assert max_rel(got.to_dense(), want) <= INFMAT_RTOL


def test_infmat_rows_sum_to_one(fixture_steps):
    F = fixture_steps["infMat"].to_dense()
    assert np.allclose(F.sum(axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("name,group,keep", [("metadata", "condition", None), ("metadata_none", None, None),
                                             ("metadata_keep", "condition", ["celltype", "UMAP_1"])])
def test_metadata(fixture_inputs, fixture_steps, name, group, keep):
    counts, metadata, lrdb = fixture_inputs
    want = read_table(os.path.join(FIXTURE, name + ".csv"))
    got = hypercom.generate_metadata(fixture_steps["infMat"], metadata, sample="sample", group=group, keep=keep, outfile=None)
    assert list(got.columns) == list(want.columns)
    for col in ["cell", "sample", "group", "celltype"]:
        if col in want.columns:
            assert list(got[col].astype(str)) == list(want[col])
    if "UMAP_1" in want.columns:
        g = pd.to_numeric(got["UMAP_1"], errors="coerce")
        w = pd.to_numeric(want["UMAP_1"], errors="coerce")
        assert max_rel(g, w) <= 1e-14


def test_saved_objects_round_trip(fixture_steps, tmp_path):
    adj = fixture_steps["adj"]
    adj.save(tmp_path / "adj.npz")
    assert np.array_equal(hypercom.load_adjacency(tmp_path / "adj.npz").to_dense(), adj.to_dense())
    infMat = fixture_steps["infMat"]
    infMat.save(tmp_path / "inf.npz")
    assert np.array_equal(hypercom.load_infMat(tmp_path / "inf.npz").to_dense(), infMat.to_dense())
