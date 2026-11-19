"""Readers for the R package's exported outputs (code/export_py_refs.R) and the tolerance contract

Tolerances (HyperCom wiki python/port.md): influence matrix relative 1e-12; sender / receiver absolute 1e-9; priorities relative
1e-9; p and p_adj with R's background pairs equal.
"""
import os

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "fixture")
FULL = os.environ.get("HYPERCOM_REFERENCE")
INFMAT_RTOL = 1e-12
SCORE_ATOL = 1e-9
PRIORITY_RTOL = 1e-9


def read_names(path):
    with open(path, encoding="utf-8") as fh:
        return np.array(fh.read().splitlines(), dtype=str)


def read_sparse(prefix):
    M = scipy.sparse.csr_matrix(scipy.io.mmread(prefix + ".mtx"))
    return M, read_names(prefix + ".rows.txt"), read_names(prefix + ".cols.txt")


def read_dense(prefix):
    dims = read_names(prefix + ".dim.txt").astype(int)
    M = np.fromfile(prefix + ".f64", dtype="<f8").reshape(dims, order="F")
    return M, read_names(prefix + ".rows.txt"), read_names(prefix + ".cols.txt")


def read_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["", "NA"])


def max_rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(a - b) / np.maximum(np.abs(b), np.finfo(np.float64).tiny)
    rel[both_nan] = 0
    rel[(a == b)] = 0

    return float(np.max(rel)) if rel.size else 0.0


def max_abs(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.any(np.isnan(a) != np.isnan(b)):
        return np.inf
    d = np.abs(a - b)
    d[np.isnan(a)] = 0

    return float(np.max(d)) if d.size else 0.0


@pytest.fixture(scope="session")
def fixture_inputs():
    X, genes, cells = read_sparse(os.path.join(FIXTURE, "input_counts"))
    metadata = pd.read_csv(os.path.join(FIXTURE, "input_metadata.csv"), dtype={"cell": str, "sample": str}).set_index("cell")
    counts = anndata.AnnData(X=scipy.sparse.csr_matrix(X.T, dtype=np.float64), obs=pd.DataFrame(index=cells),
                             var=pd.DataFrame(index=genes))
    lrdb = read_table(os.path.join(FIXTURE, "input_lrdb.csv"))

    return counts, metadata.loc[cells], lrdb


@pytest.fixture(scope="session")
def fixture_steps(fixture_inputs):
    import hypercom
    counts, metadata, lrdb = fixture_inputs
    steps = {}
    steps["counts"] = hypercom.filter_counts(counts, lrdb, outfile=None)
    steps["lrs"] = hypercom.generate_lrs_table(steps["counts"], lrdb, outfile=None)
    steps["hyperedges"] = hypercom.generate_hyperedges(steps["counts"], steps["lrs"], outfile=None)
    steps["adj"] = hypercom.generate_adjacency_matrix(steps["hyperedges"], outfile=None)
    steps["infMat"] = hypercom.generate_infMat(steps["adj"], outfile=None)
    steps["metadata"] = hypercom.generate_metadata(steps["infMat"], metadata, sample="sample", group="condition", outfile=None)

    return steps
