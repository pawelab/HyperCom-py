"""Readers for the R package's exported outputs and the fixtures shared by the tests

Two fixtures from the R package: tests/data/fixture (handwritten b999a01's outputs, code/export_py_refs.R: the graph steps) and
tests/data/fixture032 (R HyperCom 0.3.2, code/export_py_refs032.R: every step in every mode, plus the cases of the 0.3.x checks).
The port must give 0.3.2's results bit for bit (wiki python/port.md); the graph steps also match handwritten's.

R 0.3.2 inverted the hyperedge matrix with LAPACK, whose last bits depend on the CPU and BLAS; since round 1202 R and the port both
use the core's inverse (chol.h), the same bits on every computer. So the steps after the influence matrix start from R 0.3.2's
(`inf_mat`: an Influence of its woodbury factors, code/export_py_factors032.R), which the 0.3.2 outputs were made from; the port's own
(`inf_mat_py`) has the factors of R with the core's inverse to the bit (factors_core_Z.f64, code/export_py_core_z.R) and is within
INFMAT_RTOL of R 0.3.2's.
"""
import os

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse

HERE = os.path.dirname(__file__)
FIXTURE = os.path.join(HERE, "data", "fixture")
FIXTURE032 = os.path.join(HERE, "data", "fixture032")
CASES = os.path.join(FIXTURE032, "cases")
INFMAT_RTOL = 1e-12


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


def same_values(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), equal_nan=True)


def assert_same_priority(got, want):
    """The pairs in the same order with the same priority (and p, p_adj) to the bit"""
    assert got["interaction"].tolist() == want["interaction"].tolist()
    assert same_values(got["priority"], want["priority"].astype(float))
    if "p" in want.columns:
        assert same_values(got["p"], want["p"].astype(float))
        assert same_values(got["p_adj"], want["p.adj"].astype(float))


def assert_same_scores(got, want):
    """The cells in the same order with the same scores to the bit"""
    assert got["cell"].tolist() == want["cell"].tolist()
    for col in ["sender", "receiver", "dif", "avg", "max", "hypercom"]:
        assert same_values(got[col], want[col].astype(float)), col


def counts_anndata(prefix):
    """A gene x cell MatrixMarket export as a cell x gene AnnData"""
    X, genes, cells = read_sparse(prefix)
    return anndata.AnnData(X=scipy.sparse.csr_matrix(X.T, dtype=np.float64), obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=genes))


def same_pair():
    same = read_names(os.path.join(FIXTURE032, "same_pair.txt"))
    return str(same[0]), [str(same[1])]


PAIRS = {"network": (None, None), "single": ("Thbs1", ["Sdc4"]), "complex": ("Tgfb1", ["Tgfbr1", "Tgfbr2"]),
         "triple": ("Tgfb1", ["Acvr1", "Tgfbr1", "Tgfbr2"])}


def pair_of(name):
    return same_pair() if name == "same" else PAIRS[name]


@pytest.fixture(scope="session")
def fixture_inputs():
    counts = counts_anndata(os.path.join(FIXTURE, "input_counts"))
    metadata = pd.read_csv(os.path.join(FIXTURE, "input_metadata.csv"), dtype={"cell": str, "sample": str}).set_index("cell")
    lrdb = read_table(os.path.join(FIXTURE, "input_lrdb.csv"))

    return counts, metadata.loc[counts.obs_names], lrdb


def r_factors(adj, fixture=FIXTURE032):
    """R 0.3.2's influence matrix of a fixture (default fixture032) as an Influence of its woodbury factors"""
    from hypercom import influence
    f = lambda name, dtype: np.fromfile(os.path.join(fixture, "factors_" + name), dtype=dtype)
    nodes = read_names(os.path.join(fixture, "factors_nodes.txt"))
    assert list(nodes) == list(adj.nodes)
    hp, hi, hx = f("H_p.i32", "<i4"), f("H_i.i32", "<i4"), f("H_x.f64", "<f8")
    N, E = len(nodes), len(hp) - 1
    H = scipy.sparse.csc_matrix((hx, hi, hp), shape=(N, E))
    Zt = f("Z.f64", "<f8").reshape(N, E)  # Z hyperedge x node, column-major

    return influence.Influence(H, f("rs.f64", "<f8"), f("delta.f64", "<f8"), Zt, float(f("r.f64", "<f8")[0]), nodes)


def r_core_zt(fixture=FIXTURE032):
    """Z (as Zt, nodes x hyperedges) of R with the core's inverse (round 1202 on) for a fixture: the port's own must equal it"""
    E = len(np.fromfile(os.path.join(fixture, "factors_H_p.i32"), dtype="<i4")) - 1

    return np.fromfile(os.path.join(fixture, "factors_core_Z.f64"), dtype="<f8").reshape(-1, E)


@pytest.fixture(scope="session")
def fixture_steps(fixture_inputs):
    import hypercom
    counts, metadata, lrdb = fixture_inputs
    steps = {}
    steps["counts"] = hypercom.filter_counts(counts, lrdb, outfile=None)
    steps["lrs"] = hypercom.generate_lrs_table(steps["counts"], lrdb, outfile=None)
    steps["hyperedges"] = hypercom.generate_hyperedges(steps["counts"], steps["lrs"], outfile=None)
    steps["adj"] = hypercom.generate_adjacency_matrix(steps["hyperedges"], outfile=None)
    steps["inf_mat_py"] = hypercom.generate_inf_mat(steps["adj"], threads=2, outfile=None)
    steps["inf_mat"] = r_factors(steps["adj"])
    steps["metadata"] = hypercom.generate_metadata(steps["inf_mat"], metadata, sample="sample", group="condition", outfile=None)

    return steps


@pytest.fixture(scope="session")
def memory_gb():
    with open(os.path.join(FIXTURE032, "memory_gb.txt"), encoding="utf-8") as fh:
        return float(fh.read())


@pytest.fixture(scope="session")
def background():
    return read_table(os.path.join(FIXTURE032, "background_seed1.csv"))
