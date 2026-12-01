"""Memory mode: log-domain integer keys of grid entries, Λ = -ln F of the within-sample blocks in tiles, and the kernels on them

As the R package's src/f2.h, the memory-mode parts of src/influence.cpp, src/score_grids.cpp and src/screen_grids.cpp. A key
orders ln(a b / F) as an integer made from integers only (fixlog52: 2^52 ln x by 54 squarings of the mantissa, 128-bit products),
so it has R's bits on every computer: a grid entry's key is A[i] + B'[j] + Λ[i, j] (the network grid: ln D[j] - Λ[i, j], the order
of F), A = fix(ln a), B' = fix(ln b - ln D), Λ = -(ln(F[i, j] / D[j]) + ln(F[j, i] / D[i])) / 2 rounded at 2^-44, stored as 6-byte
offsets from a per-block base in 8 x 8 tiles of each block's upper triangle (about 3 B per within-sample cell pair). Only the
diagonal is skipped. Scores are within ~1e-11 of the exact kernel's, and equal to R's memory mode.

Ranking and screening: the R package's kernels from the shared C++ core (hypercom._core; src/core/score.h, screen.h) on these keys,
in ranges of buckets one after the other, each entry's bucket recomputed at each pass (the same integer rank sums at any number of
passes): always kernel.MEMORY_PASSES (3), as R (fewer passes were no faster at 100k cells and took far more memory). Memory: the tiles (3 B per within-sample cell pair) plus 6-byte key slots for a passes-th of the pairs (one pass:
every pair and its 2-byte bucket id).
"""
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph

from hypercom import _core
from hypercom import kernel
from hypercom import kernel_cpu
from hypercom import score
from hypercom import screen_cpu

KEY_BITS = kernel.KEY_BITS
TILE = 8
TILE_BYTES = 6 * TILE * TILE
SLACK = 8
PASSES = kernel.MEMORY_PASSES
SIGN = np.uint64(1 << 63)
U64 = np.uint64


def fixlog_array(x):
    """2^52 ln(x) of each positive finite double, rounded, from integers alone (the core's f2::fixlog52, R's bit for bit)"""
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty(len(x), dtype=np.int64)
    _core.fixlog52(x, out)
    return out


def fixlog52(x):
    return int(fixlog_array(np.array([x], dtype=np.float64))[0])


def round_shift(v, sh):
    """v / 2^sh rounded half up (sh >= 0), of an int64 or an int64 array"""
    if sh > 0:
        return (v + (np.int64(1) << np.int64(sh - 1))) >> np.int64(sh)
    return v


def get48(buf, pos):
    v = 0
    for k in range(6):
        v |= int(buf[pos + k]) << (8 * k)
    return v


def tile_offset(i, j):
    """Byte offset in its block of entry (i, j) of a tile at or above the diagonal tiles (i // TILE <= j // TILE)"""
    I = i // TILE
    J = j // TILE
    return TILE_BYTES * (J * (J + 1) // 2 + I) + 6 * (TILE * (j % TILE) + i % TILE)


def tile_value(buf, t0, i, j):
    """Λ - base of entry (i, j) of the block whose tiles start at t0 (below the diagonal tiles: its mirror)"""
    if i // TILE > j // TILE:
        return get48(buf, int(t0) + tile_offset(j, i))
    return get48(buf, int(t0) + tile_offset(i, j))


class Lambda:
    """Λ's tiles for the cells of a GridLayout: bytes, each block's base (int64) and byte offset, the cells' row sums D (layout
    order) and their logs, the key precision p and the within-sample entries"""

    def __init__(self, nbytes, base, toff, D, p, entries, gpu_words=None, size=None, shell=False):
        self._bytes = nbytes
        self.gpu_words = gpu_words
        self.shell = shell
        self.size = len(nbytes) if nbytes is not None else size
        self.base = base
        self.toff = toff
        self.D = D
        self.lD52 = fixlog_array(D)
        self.kD = round_shift(self.lD52, 52 - p)
        self.p = p
        self.entries = entries

    @property
    def bytes(self):
        """The tiles on the host; tiles made on the GPU (lambda_blocks_gpu) are copied here when a CPU kernel first needs them"""
        if self._bytes is None and self.gpu_words is not None:
            raw = np.zeros(self.size, dtype=np.uint8)
            words = self.gpu_words.get().view(np.uint8)
            raw[:min(len(words), self.size)] = words[:self.size]
            self._bytes = raw
        return self._bytes

    def core_args(self):
        """Λ as the core takes it (R's form): bytes, base as int64 bits in float64, toff as float64, D"""
        return (self.bytes, np.ascontiguousarray(self.base, dtype=np.int64).view(np.float64), self.toff.astype(np.float64),
                np.ascontiguousarray(self.D, dtype=np.float64))


def lambda_blocks(inf_mat, layout, threads=1, p=KEY_BITS):
    """Make the log-domain tiles of a factored influence matrix

    `lambda_blocks` returns Λ = -ln F of every within-sample block of the layout's cells, rounded to integers at 2^-p, in 8 x 8
    tiles of each block's upper triangle as 6-byte offsets from a base per block (about 3 B per within-sample cell pair), made a
    panel of columns at a time from the factors. Each block is made twice: libm estimates first give its base, then the exact keys.

    Args:
        inf_mat: An Influence (factored)
        layout: A GridLayout from score.grid_cells
        threads: An integer number of threads
        p: The fractional bits of the keys
    Returns:
        A Lambda
    """
    kernel.check_cell_pairs(layout.sizes)
    cell = np.ascontiguousarray(layout.node_idx, dtype=np.int32)
    toff = np.zeros(len(layout.sizes))
    total = _core.lambda_layout(cell, layout.sample_ids, len(inf_mat.nodes), toff)
    buf = np.zeros(total + SLACK, dtype=np.uint8)
    base = np.zeros(len(layout.sizes))
    _core.influence_lambda(*inf_mat.core_slots(), inf_mat.rs, inf_mat.delta, inf_mat.Zt.T, inf_mat.r, cell, layout.sample_ids, p, threads,
                           buf, toff, base)
    base = base.view(np.int64)
    toff = toff.astype(np.int64)
    D = inf_mat.rs[layout.node_idx].astype(np.float64)

    return Lambda(buf, base, toff, D, p, kernel.cell_pairs(layout.sizes))


def lambda_shell(inf_mat, layout, p=KEY_BITS):
    """The Lambda of a layout whose tiles the GPU makes in chunks when it sweeps them (kernel_sweep): the cells' row sums and their
    logs, no tiles here"""
    kernel.check_cell_pairs(layout.sizes)
    D = np.asarray(inf_mat.rs, dtype=np.float64)[layout.node_idx]

    return Lambda(None, np.zeros(len(layout.sizes), dtype=np.int64), np.zeros(len(layout.sizes), dtype=np.int64), D, p,
                  kernel.cell_pairs(layout.sizes), size=0, shell=True)


LAMBDA_MARGIN = 1 << 20


def gpu_lambda_base(mm, bad):
    """The base of a block's (or chunk's) tiles made on the GPU: its least entry less LAMBDA_MARGIN, which moves no key (mm: a GPU
    array of its least and largest entries; bad: the GPU's count of entries of influence 0)"""
    if int(bad.get()[0]):
        raise ValueError("memory mode: cells of one sample are not connected in the hypergraph (influence 0), which memory mode cannot "
                         "score; give more memory with memory_gb so the exact kernels are used")
    lo, hi = (int(x) for x in mm.get())
    if lo > hi:
        lo = hi = 0
    base = lo - LAMBDA_MARGIN
    if (hi + LAMBDA_MARGIN - base) >> 48:
        raise ValueError("memory mode: the influence values of a sample span too wide a range for its keys; give more memory with "
                         "memory_gb so the exact kernels are used")

    return base


def lambda_blocks_gpu(inf_mat, layout, p=KEY_BITS):
    """Make memory mode's tiles on the GPU

    `lambda_blocks_gpu` returns the Lambda of lambda_blocks with its tiles on the GPU (gpu_words): the same keys, every entry made by
    the core's arithmetic (gpu/grid.cuh lambda_pass: the factors' sums in the core's order, fixlog52 in integers), so the same scores;
    each block's base is its least entry less LAMBDA_MARGIN, which moves no key. The host holds no tiles (they are copied back only
    for a CPU kernel).

    Args:
        inf_mat: An Influence (factored)
        layout: A GridLayout from score.grid_cells
        p: The fractional bits of the keys
    Returns:
        A Lambda
    """
    import cupy as cp
    from hypercom import kernel_gpu
    kernel.check_cell_pairs(layout.sizes)
    if int(np.max(layout.sizes)) > 65535:
        raise kernel_gpu.internal_error("a sample of more than 65535 cells for tiles made whole")
    cell = np.ascontiguousarray(layout.node_idx, dtype=np.int32)
    toff = np.zeros(len(layout.sizes))
    total = _core.lambda_layout(cell, layout.sample_ids, len(inf_mat.nodes), toff)
    toff = toff.astype(np.int64)
    fac = kernel_gpu.gpu_factors(inf_mat)
    N, rc = fac["N"], fac["rc"]
    nptr, nedge, nyg, Zen = fac["nptr"], fac["nedge"], fac["ny"], fac["Zen"]
    mod = kernel_gpu.module()
    D = np.asarray(inf_mat.rs, dtype=np.float64)[layout.node_idx]
    words = cp.zeros((total + SLACK + 1) // 2, dtype=cp.uint16)
    lam = cp.full(total // 6, np.iinfo(np.int64).min, dtype=cp.int64)
    bad = cp.zeros(1, dtype=cp.uint32)
    wide = cp.zeros(1, dtype=cp.uint32)
    base = np.zeros(len(layout.sizes), dtype=np.int64)
    sh = 52 - p
    for b, s in enumerate(layout.sizes.tolist()):
        if s < 2:
            continue
        st = int(layout.starts[b])
        cell_b = cp.asarray(cell[st:st + s])
        Dn = cp.asarray(D[st:st + s])
        mm = cp.asarray(np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64))
        grid = (-(-s // 256), s)
        for ps in (0, 1):
            mod.get_function("lambda_pass")(grid, (256,), (np.int32(ps), cell_b, np.int64(s), np.int64(toff[b] // 6), nptr, nedge, nyg, Zen,
                                                          np.int64(N), Dn, np.float64(rc), np.int32(sh), lam, mm, bad))
        base[b] = gpu_lambda_base(mm, bad)
        T = -(-s // TILE)
        n6 = TILE_BYTES * (T * (T + 1) // 2) // 6
        mod.get_function("lambda_write")((-(-n6 // 256),), (256,), (lam, np.int64(toff[b] // 6), np.int64(n6), np.int64(base[b]), words,
                                                                    wide))
    if int(wide.get()[0]):
        raise kernel_gpu.internal_error("an entry of Lambda outside its block's range")
    del lam
    cp.get_default_memory_pool().free_all_blocks()

    return Lambda(None, base, toff, D, p, kernel.cell_pairs(layout.sizes), gpu_words=words, size=total + SLACK)


def node_components(inf_mat):
    """The connected part of each node of a factored influence matrix's hypergraph"""
    H = scipy.sparse.csr_matrix(inf_mat.H)
    N, E = H.shape
    G = scipy.sparse.bmat([[None, H], [H.T, None]])
    n_comp, label = scipy.sparse.csgraph.connected_components(G, directed=False)

    return label[:N]


def is_connected(inf_mat):
    return len(np.unique(node_components(inf_mat))) == 1


def check_connected(inf_mat, exact):
    """Stop unless the hypergraph of a factored influence matrix is connected (memory mode cannot take the log of influence 0)"""
    label = node_components(inf_mat)
    N = len(label)
    if len(np.unique(label)) > 1:
        outside = int(np.sum(label != label[0]))
        raise ValueError(f"memory mode needs a connected hypergraph, but {outside} of its {N} nodes have no path to the others (influence "
                         "0), which memory mode cannot score: make the hyperedges with generate_hyperedges, which keeps the largest "
                         f"connected part, or give the exact kernels' {kernel.format_gb(exact)} with the memory_gb argument")


def check_tiles(A, B, entries):
    if not (np.all(A > 0) and np.all(np.isfinite(A)) and np.all(B > 0) and np.all(np.isfinite(B))):
        raise ValueError("some cells have an influence of 0 on a gene of these pairs (no path of hyperedges joins them), which memory mode "
                         "cannot score; the exact kernels need about " + kernel.format_gb(kernel.kernel_memory(entries)["exact"])
                         + ": give that with the memory_gb argument")


def grid_keys(lam, row_sample, a, b, net, sh, base, lD52, kD, c1, c2):
    """Per-cell key parts of a grid: key(i, j) = c1[i] + c2[j] + sgn Λ'[i, j] (Λ' = Λ - base); sgn is -1 for the network grid"""
    bs = base[row_sample]
    if net:
        c1[:] = 0
        c2[:] = kD - bs
    else:
        c1[:] = round_shift(fixlog_array(a), sh)
        c2[:] = round_shift(fixlog_array(b) - lD52, sh) + bs


def key_parts_of(layout):
    """A function giving a grid's per-cell key parts c1, c2 (grid_keys) from net, a and b, for the layout's tiles"""
    lam = layout.lam
    n = layout.n
    sh = 52 - lam.p

    def key_parts(net, a, b):
        c1 = np.empty(n, dtype=np.int64)
        c2 = np.empty(n, dtype=np.int64)
        grid_keys(None, layout.row_sample, a, b, net, sh, lam.base, lam.lD52, lam.kD, c1, c2)
        return c1, c2

    return key_parts


def score_grids_lambda(layout, A, B, lig, rec, threads, backend="cpu"):
    """Score many grids in memory mode; sender and receiver cell x grid arrays in layout order

    The keys of each grid are ranked by the core's kernel in the layout's passes (PASSES, 3, as R), or on the GPU (kernel_gpu)."""
    if any(l >= 0 for l in lig):
        check_tiles(A, B, layout.lam.entries)
    if score.gpu_for(backend, layout):
        from hypercom import kernel_gpu
        return kernel_gpu.score_grids_gpu(layout, A, B, lig, rec, threads, key_parts_of(layout))
    passes = PASSES if layout.passes is None else layout.passes
    A, B, lig, rec = kernel_cpu.core_inputs(A, B, lig, rec)
    sender = np.zeros((layout.n, len(lig)), order="F")
    receiver = np.zeros((layout.n, len(lig)), order="F")
    _core.score_lambda(*layout.lam.core_args(), A, B, layout.sample_ids, lig, rec, threads, layout.lam.p, passes, sender, receiver)

    return sender, receiver


def screen_lambda(layout, A, B, lig, rec, threads, backend="cpu", keep_ids=False):
    """Bound the sender and receiver scores of many grids in memory mode; four cell x grid arrays in layout order"""
    check_tiles(A, B, layout.lam.entries)
    if score.gpu_for(backend, layout):
        from hypercom import kernel_gpu
        return kernel_gpu.screen_grids_gpu(layout, A, B, lig, rec, threads, key_parts_of(layout))
    A, B, lig, rec = kernel_cpu.core_inputs(A, B, lig, rec)
    out = [np.empty((layout.n, len(lig)), order="F") for _ in range(4)]
    _core.screen_lambda(*layout.lam.core_args(), A, B, layout.sample_ids, lig, rec, threads, screen_cpu.id_budget(layout.total, True),
                        keep_ids, layout.lam.p, *out)

    return dict(zip(screen_cpu.NAMES, out))
