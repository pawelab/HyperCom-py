"""Steps 0-5 against the R package: handwritten's (b999a01) graph steps and R 0.3.2's influence matrix and metadata"""
import os

import numpy as np
import pandas as pd
import pytest

import hypercom
from conftest import FIXTURE, FIXTURE032, INFMAT_RTOL, max_rel, r_core_zt, read_dense, read_sparse, read_table


def test_filter_counts(fixture_steps):
    M, cells, genes = read_sparse(os.path.join(FIXTURE, "counts"))
    got = fixture_steps["counts"]
    assert list(got.obs_names) == list(cells)
    assert list(got.var_names) == list(genes)
    assert np.array_equal(got.X.toarray(), M.toarray())


@pytest.mark.parametrize("folder", [FIXTURE, FIXTURE032])
def test_lrs(fixture_steps, folder):
    want = read_table(os.path.join(folder, "lrs.csv"))
    pd.testing.assert_frame_equal(fixture_steps["lrs"].reset_index(drop=True).astype(object), want.astype(object), check_dtype=False)


def test_hyperedges(fixture_steps):
    want = read_table(os.path.join(FIXTURE032, "hyperedges.csv"))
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


def test_inf_mat_is_r032(fixture_steps):
    """The port's own influence matrix is R's: its factors to the bit (R with the core's inverse, any computer), within INFMAT_RTOL
    of R 0.3.2's (LAPACK); R 0.3.2's factors give R 0.3.2's matrix to the bit"""
    want, rows, cols = read_dense(os.path.join(FIXTURE032, "infMat"))
    got = fixture_steps["inf_mat_py"]
    assert list(got.nodes) == list(rows)
    assert max_rel(got.to_dense(), want) <= INFMAT_RTOL
    assert np.array_equal(got.Zt, r_core_zt())
    assert np.array_equal(got.delta, fixture_steps["inf_mat"].delta)
    assert np.array_equal(fixture_steps["inf_mat"].to_dense(), want)


@pytest.mark.parametrize("method", ["woodbury", "chol", "lu"])
def test_inf_mat_methods_vs_handwritten(fixture_steps, method):
    want, rows, cols = read_dense(os.path.join(FIXTURE, "infMat"))
    got = hypercom.generate_inf_mat(fixture_steps["adj"], method=method, outfile=None)
    assert list(got.nodes) == list(rows)
    assert max_rel(got.to_dense(), want) <= INFMAT_RTOL


def test_inf_mat_restart(fixture_steps):
    want, rows, cols = read_dense(os.path.join(FIXTURE, "infMat_r03"))
    got = hypercom.generate_inf_mat(fixture_steps["adj"], r=0.3, outfile=None)
    assert max_rel(got.to_dense(), want) <= INFMAT_RTOL


def test_inf_mat_threads_and_rows(fixture_steps):
    F = fixture_steps["inf_mat_py"].to_dense()  # the port's own, made on 2 threads
    assert np.allclose(F.sum(axis=1), 1, atol=1e-12)
    assert np.array_equal(hypercom.generate_inf_mat(fixture_steps["adj"], threads=1, outfile=None).to_dense(), F)


@pytest.mark.parametrize("r", [0, 1.5, True, "0.5"])
def test_bad_restart(fixture_steps, r):
    with pytest.raises(ValueError, match="r must be"):
        hypercom.generate_inf_mat(fixture_steps["adj"], r=r, method="lu", outfile=None)


@pytest.mark.parametrize("name,group", [("metadata", "condition"), ("metadata_none", None)])
def test_metadata(fixture_inputs, fixture_steps, name, group):
    counts, metadata, lrdb = fixture_inputs
    want = read_table(os.path.join(FIXTURE032, name + ".csv"))
    got = hypercom.generate_metadata(fixture_steps["inf_mat"], metadata, sample="sample", group=group, outfile=None)
    assert list(got.columns) == list(want.columns)
    assert (got.astype(str).to_numpy() == want.astype(str).to_numpy()).all()


def test_metadata_keep_vs_handwritten(fixture_inputs, fixture_steps):
    counts, metadata, lrdb = fixture_inputs
    want = read_table(os.path.join(FIXTURE, "metadata_keep.csv"))
    got = hypercom.generate_metadata(fixture_steps["inf_mat"], metadata, sample="sample", group="condition", keep=["celltype", "UMAP_1"],
                                     outfile=None)
    assert list(got.columns) == list(want.columns)
    assert list(got["celltype"].astype(str)) == list(want["celltype"])
    cells = got["sample"].astype(str) != "gene"
    assert max_rel(got.loc[cells, "UMAP_1"], want.loc[cells, "UMAP_1"].astype(float)) <= 1e-14
    assert got.loc[~cells, "UMAP_1"].isna().all()


def test_saved_objects_round_trip(fixture_steps, tmp_path):
    adj = fixture_steps["adj"]
    adj.save(tmp_path / "adj.npz")
    assert np.array_equal(hypercom.load_adjacency(tmp_path / "adj.npz").to_dense(), adj.to_dense())
    inf_mat = fixture_steps["inf_mat"]
    inf_mat.save(tmp_path / "inf.npz")
    assert np.array_equal(hypercom.load_inf_mat(tmp_path / "inf.npz").to_dense(), inf_mat.to_dense())
