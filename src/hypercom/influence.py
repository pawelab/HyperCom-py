"""Pipeline step 4: the influence matrix (methods woodbury, lu, chol; woodbury kept as its factors)

The woodbury factors and blocks are the R package's, from the shared C++ core (hypercom._core; csrc/core/influence.h): every entry
is summed over its node's hyperedges in ascending order, so entries that are equal in exact arithmetic (cells with the same genes)
come out equal to the bit, and exactly tied scores stay tied as in R. BLAS products would round them differently by position and
break those ties. The inverse of the hyperedge matrix is the core's too (csrc/core/chol.h, no LAPACK), so the factors are R's to the
bit on every computer.
"""
import numpy as np
import scipy.linalg
import scipy.linalg.lapack
import scipy.sparse

from hypercom import _core
from hypercom import hypergraph
from hypercom import utils


def csc_slots(H):
    """The slots of a node x hyperedge incidence as a CSC matrix (R's dgCMatrix): column pointers, row indices (int32), counts"""
    Hc = scipy.sparse.csc_matrix(H)
    Hc.sort_indices()
    return (np.ascontiguousarray(Hc.indptr, dtype=np.int32), np.ascontiguousarray(Hc.indices, dtype=np.int32),
            np.ascontiguousarray(Hc.data, dtype=np.float64))


class Influence:
    """Influence matrix of a hypergraph, stored as its factors

    F = r Delta^-1 D + r (1 - r) Y Z, with H the node x hyperedge incidence, D the row sums of the adjacency (rs),
    Delta = D + (1 - r) diag(H H'), Y = H / Delta and Z = C^-1 Y' D (hyperedge x node, kept as its transpose Zt). `block(rows,
    cols)` makes a dense block (Fortran order, on `threads` threads), `to_dense()` the whole matrix (nodes squared doubles).
    """

    def __init__(self, H, rs, delta, Zt, r, nodes, threads=None):
        self.H = H.tocsr()
        self.H.sort_indices()
        self.hp, self.hi, self.hx = csc_slots(self.H)
        self.rs = np.ascontiguousarray(rs, dtype=np.float64)
        self.delta = np.ascontiguousarray(delta, dtype=np.float64)
        self.Zt = np.ascontiguousarray(Zt, dtype=np.float64)
        self.r = float(r)
        self.nodes = np.asarray(nodes, dtype=str)
        self.threads = utils.get_threads(threads)

    def core_slots(self):
        """H's CSC slots and the number of nodes, as the core takes them"""
        return self.hp, self.hi, self.hx, len(self.nodes)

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
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        cols = np.ascontiguousarray(cols, dtype=np.int32)
        out = np.empty((len(rows), len(cols)), order="F")
        _core.influence_block(*self.core_slots(), self.rs, self.delta, self.Zt.T, self.r, rows, cols, self.threads, out)

        return out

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
        raise ValueError(f"r must be one number above 0 and at most 1 (the restart probability, e.g. r=0.5); got {r!r}")


def check_rcond(rcond):
    if rcond < np.finfo(np.float64).eps:
        raise ValueError(f"the influence matrix cannot be computed: its system is numerically singular (reciprocal condition number "
                         f"{rcond:.3g}); use a larger restart probability r, e.g. the default r=0.5")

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


def solve_chol(A, rs, r, threads=1, core=False):
    """F = r D^-1/2 S^-1 D^1/2 with S = I - (1 - r) D^-1/2 A D^-1/2, in R's arithmetic; S^-1 by scipy's LAPACK, or by the core's
    inverse (core=True: woodbury's dense matrix on small data, R's to the bit)"""
    s = 1 / np.sqrt(rs)
    if core:  # the core reads the lower triangle: entry (i, j), i > j, as R's ((A_ij s_j) s_i) (1 - r) of its upper triangle
        S = -(1 - r) * (A * s[None, :] * s[:, None])
    else:  # cho_factor reads the upper triangle: entry (i, j), i < j, as R's ((A_ij s_i) s_j) (1 - r)
        S = -(1 - r) * (A * s[:, None] * s[None, :])
    S[np.diag_indices_from(S)] += 1
    if core:
        Sinv = np.asfortranarray(S)
        positive_definite, column, rcond = _core.spd_inverse(Sinv, threads)
        if not positive_definite:
            raise ValueError("the influence matrix cannot be computed by method \"woodbury\": its system is not positive definite; use "
                             "method=\"lu\" (inf_mat_method=\"lu\" in run())")
        check_rcond(rcond)
    else:
        anorm = np.abs(S).sum(axis=0).max()
        try:
            c, lower = scipy.linalg.cho_factor(S, check_finite=False)
        except np.linalg.LinAlgError:
            raise ValueError("the influence matrix cannot be computed by method \"chol\": its system is not positive definite; use "
                             "method=\"lu\" (inf_mat_method=\"lu\" in run())") from None
        rcond, info = scipy.linalg.lapack.dpocon(c, anorm, uplo="L" if lower else "U")
        check_rcond(rcond)
        Sinv = scipy.linalg.cho_solve((c, lower), np.eye(len(rs)), check_finite=False)

    return (Sinv * (r * s)[:, None]) * (1 / s)[None, :]


def influence_factors(adj, rs, r, threads=1):
    """Factor the influence matrix through the hyperedges

    `influence_factors` returns the influence matrix of a hypergraph as an Influence

    This function takes an adjacency, its row sums and the restart probability and returns the factors of the influence matrix
    F = r Delta^-1 D + r (1 - r) Y Z (Woodbury identity), inverting a hyperedge x hyperedge matrix instead of a node x node one.

    Args:
        adj: An Adjacency
        rs: A numeric array of the row sums of the adjacency
        r: A double between 0 and 1 representing the restart probability
        threads: An integer number of threads
    Returns:
        An Influence
    """
    N, E = adj.H.shape
    hp, hi, hx = csc_slots(adj.H)
    rs = np.ascontiguousarray(rs, dtype=np.float64)
    delta = np.empty(N)
    Cinv = np.zeros((E, E), order="F")
    _core.woodbury_delta_c(hp, hi, hx, N, rs, float(r), threads, delta, Cinv)
    positive_definite, column, rcond = _core.spd_inverse(Cinv, threads)
    if not positive_definite:
        raise ValueError("the influence matrix cannot be factored by method \"woodbury\": its hyperedge matrix is not positive definite; "
                         "use method=\"lu\" (inf_mat_method=\"lu\" in run())")
    check_rcond(rcond)
    Zt = np.zeros((N, E))
    _core.woodbury_z(hp, hi, hx, N, delta, Cinv, rs, threads, Zt.T)

    return Influence(adj.H, rs, delta, Zt, r, adj.nodes, threads)


def generate_inf_mat(adj, *, r=0.5, method=None, threads=None, outfile=None):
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
    method = check_method(method)
    if not isinstance(adj, hypergraph.Adjacency):
        raise TypeError("adj must be an Adjacency from generate_adjacency_matrix")
    check_restart(r)
    inf_mat = influence_of(adj, r, method, threads)

    if outfile is not None:
        inf_mat.save(outfile)
    return inf_mat


def check_inf_mat(inf_mat, adj=None):
    """Stop unless inf_mat is an influence matrix from generate_inf_mat (and adj, when given, an adjacency from
    generate_adjacency_matrix), saying so when the two are swapped"""
    if adj is not None and isinstance(adj, (Influence, DenseInfluence)) and isinstance(inf_mat, hypergraph.Adjacency):
        raise TypeError("adj and inf_mat are swapped: give the adjacency from generate_adjacency_matrix first, then the influence matrix "
                        "from generate_inf_mat, e.g. prioritize_lr(lrs, adj, inf_mat, metadata)")
    if adj is not None and not isinstance(adj, hypergraph.Adjacency):
        raise TypeError("adj must be an Adjacency from generate_adjacency_matrix, not " + utils.type_article(adj))
    if not isinstance(inf_mat, (Influence, DenseInfluence)):
        raise TypeError("inf_mat must be an influence matrix from generate_inf_mat (or load_inf_mat), not " + utils.type_article(inf_mat))

    return None


def check_method(method, arg="method"):
    """Return the influence method, "woodbury" for None, or stop naming the argument (arg)"""
    if method is None:
        return "woodbury"
    if method not in ("woodbury", "lu", "chol"):
        raise ValueError(f"{arg} must be \"woodbury\", \"lu\" or \"chol\"; got {method!r}")

    return method


def influence_of(adj, r, method, threads):
    """generate_inf_mat on checked arguments (check_method, check_restart)"""
    if len(adj.nodes) == 0:
        raise ValueError("the adjacency matrix has no nodes: no ligand or receptor gene is expressed in any cell")
    H = adj.H
    rs = H @ np.asarray(H.sum(axis=0)).ravel() - np.asarray(H.multiply(H).sum(axis=1)).ravel()
    if not np.all(np.isfinite(rs)):
        raise ValueError("adj needs finite weights: make it with generate_adjacency_matrix")
    if not np.all(rs > 0):
        raise ValueError("every node of adj needs a neighbour (positive row sums): make adj with generate_adjacency_matrix, which leaves "
                         "out nodes without one")

    if method == "woodbury" and H.shape[1] < H.shape[0]:
        inf_mat = influence_factors(adj, rs, r, utils.get_threads(threads))
    elif method == "lu":
        inf_mat = DenseInfluence(solve_lu(adj.to_dense(), rs, r), adj.nodes)
    elif method == "chol":
        inf_mat = DenseInfluence(solve_chol(adj.to_dense(), rs, r), adj.nodes)
    else:
        inf_mat = DenseInfluence(solve_chol(adj.to_dense(), rs, r, utils.get_threads(threads), core=True), adj.nodes)

    return inf_mat


def load_inf_mat(path):
    f = np.load(path)
    if str(f["kind"]) == "dense":
        return DenseInfluence(f["F"], f["nodes"])
    H = scipy.sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))

    return Influence(H, f["rs"], f["delta"], f["Zt"], float(f["r"]), f["nodes"])
