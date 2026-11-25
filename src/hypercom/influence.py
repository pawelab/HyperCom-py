"""Pipeline step 4: the influence matrix (methods woodbury, lu, chol; woodbury kept as its factors)

The woodbury factors and blocks follow the R package's src/influence.cpp loop for loop: every entry is summed over its node's
hyperedges in ascending order, so entries that are equal in exact arithmetic (cells with the same genes) come out equal to the bit,
and exactly tied scores stay tied as in R. BLAS products would round them differently by position and break those ties.
"""
import numba
import numpy as np
import scipy.linalg
import scipy.linalg.lapack
import scipy.sparse

from hypercom import hypergraph
from hypercom import utils


@numba.njit(cache=True, error_model="numpy")
def woodbury_delta(nptr, nh, rs, c):
    n = len(rs)
    delta = np.empty(n)
    for i in range(n):
        sq = 0.0
        for k in range(nptr[i], nptr[i + 1]):
            sq += nh[k] * nh[k]
        delta[i] = rs[i] + c * sq

    return delta


@numba.njit(parallel=True, cache=True, error_model="numpy")
def woodbury_c(hp, hi, hx, nptr, nedge, nh, delta, c, E):
    Ct = np.zeros((E, E))
    for f in numba.prange(E):
        col = Ct[f]
        for k in range(hp[f], hp[f + 1]):
            i = hi[k]
            yf = hx[k] / delta[i]
            for q in range(nptr[i], nptr[i + 1]):
                if nedge[q] >= f:
                    col[nedge[q]] += nh[q] * yf
        for e in range(f, E):
            col[e] = (1.0 if e == f else 0.0) - c * col[e]

    return Ct


@numba.njit(parallel=True, cache=True, error_model="numpy")
def woodbury_z(nptr, nedge, ny, rs, Cinv):
    n = len(rs)
    E = Cinv.shape[0]
    Zt = np.zeros((n, E))
    for j in numba.prange(n):
        zc = Zt[j]
        for k in range(nptr[j], nptr[j + 1]):
            wj = ny[k] * rs[j]
            cf = Cinv[nedge[k]]
            for e in range(E):
                zc[e] += cf[e] * wj

    return Zt


@numba.njit(parallel=True, cache=True, error_model="numpy")
def fill_block(nptr, nedge, ny, Zc, rows, cols, rs, delta, r):
    nr = len(rows)
    nc = len(cols)
    rc = r * (1 - r)
    out = np.empty((nr, nc))
    for ii in numba.prange(nr):
        i = rows[ii]
        acc = np.zeros(nc)
        for k in range(nptr[i], nptr[i + 1]):
            y = ny[k]
            ze = Zc[nedge[k]]
            for jj in range(nc):
                acc[jj] += y * ze[jj]
        for jj in range(nc):
            f = rc * acc[jj]
            if i == cols[jj]:
                f += r * rs[i] / delta[i]
            out[ii, jj] = f

    return out


class Influence:
    """Influence matrix of a hypergraph, stored as its factors

    F = r Delta^-1 D + r (1 - r) Y Z, with H the node x hyperedge incidence, D the row sums of the adjacency (rs),
    Delta = D + (1 - r) diag(H H'), Y = H / Delta and Z = C^-1 Y' D (hyperedge x node, kept as its transpose Zt). `block(rows,
    cols)` makes a dense block, `to_dense()` the whole matrix (nodes squared doubles).
    """

    def __init__(self, H, rs, delta, Zt, r, nodes):
        self.H = H.tocsr()
        self.H.sort_indices()
        self.rs = np.asarray(rs, dtype=np.float64)
        self.delta = np.asarray(delta, dtype=np.float64)
        self.Zt = np.ascontiguousarray(Zt)
        self.r = float(r)
        self.nodes = np.asarray(nodes, dtype=str)
        self.ny = self.H.data / np.repeat(self.delta, np.diff(self.H.indptr))

    @property
    def shape(self):
        return (len(self.nodes), len(self.nodes))

    @property
    def Z(self):
        return self.Zt.T

    def __repr__(self):
        return (f"HyperCom influence matrix of {len(self.nodes)} nodes (r = {self.r}), stored as its factors through "
                f"{self.H.shape[1]} hyperedges")

    def positions(self, names):
        return utils.node_positions(list(names), self.nodes)

    def block(self, rows, cols):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        Zc = np.ascontiguousarray(self.Zt[cols].T)

        return fill_block(self.H.indptr, self.H.indices, self.ny, Zc, rows, cols, self.rs, self.delta, self.r)

    def to_dense(self):
        idx = np.arange(len(self.nodes))

        return self.block(idx, idx)

    def save(self, outfile):
        utils.check_outfile(outfile)
        np.savez(outfile, kind="factored", data=self.H.data, indices=self.H.indices, indptr=self.H.indptr,
                 shape=np.array(self.H.shape), rs=self.rs, delta=self.delta, Zt=self.Zt, r=self.r, nodes=self.nodes)

        return None


class DenseInfluence:
    """Influence matrix of a hypergraph as a dense node x node matrix"""

    def __init__(self, F, nodes):
        self.F = F
        self.nodes = np.asarray(nodes, dtype=str)

    @property
    def shape(self):
        return self.F.shape

    def __repr__(self):
        return f"HyperCom influence matrix of {len(self.nodes)} nodes (dense)"

    def positions(self, names):
        return utils.node_positions(list(names), self.nodes)

    def block(self, rows, cols):
        return self.F[np.ix_(np.asarray(rows), np.asarray(cols))]

    def to_dense(self):
        return self.F

    def save(self, outfile):
        utils.check_outfile(outfile)
        np.savez(outfile, kind="dense", F=self.F, nodes=self.nodes)

        return None


def check_restart(r):
    if isinstance(r, bool) or not (isinstance(r, (int, float, np.integer, np.floating)) and 0 < r <= 1):
        raise ValueError("r must be one number in (0, 1]")


def check_rcond(rcond):
    if rcond < np.finfo(np.float64).eps:
        raise ValueError(f"system is computationally singular: reciprocal condition number = {rcond:g}")

    return None


def solve_lu(A, rs, r):
    M = -((1 - r) * (A / rs[:, None]))
    M[np.diag_indices_from(M)] += 1
    anorm = np.abs(M).sum(axis=0).max()
    lu, piv = scipy.linalg.lu_factor(M, check_finite=False)
    rcond, info = scipy.linalg.lapack.dgecon(lu, anorm, norm="1")
    check_rcond(rcond)
    F = scipy.linalg.lu_solve((lu, piv), np.eye(len(rs)), check_finite=False)

    return r * F


def solve_chol(A, rs, r):
    s = 1 / np.sqrt(rs)
    S = -(1 - r) * (A * s[:, None] * s[None, :])
    S[np.diag_indices_from(S)] += 1
    anorm = np.abs(S).sum(axis=0).max()
    try:
        c, lower = scipy.linalg.cho_factor(S, check_finite=False)
    except np.linalg.LinAlgError:
        raise ValueError("the system is not positive definite (use method=\"lu\")")
    rcond, info = scipy.linalg.lapack.dpocon(c, anorm, uplo="L" if lower else "U")
    check_rcond(rcond)
    Sinv = scipy.linalg.cho_solve((c, lower), np.eye(len(rs)), check_finite=False)

    return (r * s)[:, None] * Sinv / s[None, :]


def influence_factors(adj, rs, r):
    """Factor the influence matrix through the hyperedges

    `influence_factors` returns the influence matrix of a hypergraph as an Influence

    This function takes an adjacency, its row sums and the restart probability and returns the factors of the influence matrix
    F = r Delta^-1 D + r (1 - r) Y Z (Woodbury identity), inverting a hyperedge x hyperedge matrix instead of a node x node one.

    Args:
        adj: An Adjacency
        rs: A numeric array of the row sums of the adjacency
        r: A double between 0 and 1 representing the restart probability
    Returns:
        An Influence
    """
    H = adj.H.tocsr()
    H.sort_indices()
    Hc = H.tocsc()
    Hc.sort_indices()
    E = H.shape[1]
    c = 1 - r
    delta = woodbury_delta(H.indptr, H.data, rs, c)
    ny = H.data / np.repeat(delta, np.diff(H.indptr))

    Ct = woodbury_c(Hc.indptr, Hc.indices, Hc.data, H.indptr, H.indices, H.data, delta, c, E)
    L = Ct.T
    S = np.tril(L) + np.tril(L, -1).T
    anorm = np.abs(S).sum(axis=0).max()
    chol, info = scipy.linalg.lapack.dpotrf(L, lower=1, clean=1)
    if info != 0:
        raise ValueError(f"the hyperedge matrix is not positive definite (LAPACK dpotrf info {info}; use method=\"lu\")")
    rcond, info = scipy.linalg.lapack.dpocon(chol, anorm, uplo="L")
    check_rcond(rcond)
    Cinv, info = scipy.linalg.lapack.dpotri(chol, lower=1)
    if info != 0:
        raise ValueError(f"LAPACK dpotri failed with info {info}")
    Cinv = np.tril(Cinv) + np.tril(Cinv, -1).T
    Zt = woodbury_z(H.indptr, H.indices, ny, rs, np.ascontiguousarray(Cinv))

    return Influence(H, rs, delta, Zt, r, adj.nodes)


def generate_inf_mat(adj, *, r=0.5, method=None, threads=None, outfile="4.inf_mat.npz"):
    """Calculate influence matrix of hypergraph

    `generate_inf_mat` returns the influence matrix of the hypergraph

    This function takes an adjacency and returns its influence matrix by heat diffusion (a random walk with restart),
    r (I - (1 - r) adj / D)^-1 with D the row sums of adj. Three methods give the same matrix up to rounding (about 1e-15
    relative, which can reorder exactly tied scores):

    - "woodbury" (the default) works through the hyperedges, so no node x node matrix is made. Small data with at least as many
      hyperedges as nodes get the dense matrix of "chol", which is then no bigger.
    - "lu" and "chol" make the dense matrix.

    All methods stop when the matrix cannot be inverted (r near 0).

    Args:
        adj: An Adjacency from generate_adjacency_matrix
        r: A double in (0, 1] representing the restart probability
        method: A string naming the method: "woodbury", "lu" or "chol"; None (the default) is "woodbury"
        threads: A number of threads for "woodbury", None for one per physical core; the matrix does not depend on it
        outfile: A string naming the output file (npz), or None to write none
    Returns:
        An Influence (method "woodbury", unless there are at least as many hyperedges as nodes) or a DenseInfluence
    """
    if method is None:
        method = "woodbury"
    if method not in ("woodbury", "lu", "chol"):
        raise ValueError("method must be \"woodbury\", \"lu\" or \"chol\"")
    if not isinstance(adj, hypergraph.Adjacency):
        raise TypeError("adj must be an Adjacency from generate_adjacency_matrix")
    if len(adj.nodes) == 0:
        raise ValueError("the adjacency matrix has no nodes: no ligand or receptor gene is expressed in any cell")
    check_restart(r)
    H = adj.H
    rs = H @ np.asarray(H.sum(axis=0)).ravel() - np.asarray(H.multiply(H).sum(axis=1)).ravel()
    if not np.all(np.isfinite(rs)):
        raise ValueError("the adjacency needs finite weights")
    if not np.all(rs > 0):
        raise ValueError("every node of adj needs neighbours (positive row sums)")

    if method == "woodbury" and H.shape[1] < H.shape[0]:
        numba.set_num_threads(utils.get_threads(threads))
        inf_mat = influence_factors(adj, rs, r)
    elif method == "lu":
        inf_mat = DenseInfluence(solve_lu(adj.to_dense(), rs, r), adj.nodes)
    else:
        inf_mat = DenseInfluence(solve_chol(adj.to_dense(), rs, r), adj.nodes)

    if outfile is not None:
        inf_mat.save(outfile)
    return inf_mat


def load_inf_mat(path):
    f = np.load(path)
    if str(f["kind"]) == "dense":
        return DenseInfluence(f["F"], f["nodes"])
    H = scipy.sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))

    return Influence(H, f["rs"], f["delta"], f["Zt"], float(f["r"]), f["nodes"])
