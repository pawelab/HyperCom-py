"""Memory mode: log-domain integer keys of grid entries, Λ = -ln F of the within-sample blocks in tiles, and the kernels on them

As the R package's src/f2.h, the memory-mode parts of src/influence.cpp, src/score_grids.cpp and src/screen_grids.cpp. A key
orders ln(a b / F) as an integer made from integers only (fixlog52: 2^52 ln x by 54 squarings of the mantissa, 128-bit products),
so it has R's bits on every computer: a grid entry's key is A[i] + B'[j] + Λ[i, j] (the network grid: ln D[j] - Λ[i, j], the order
of F), A = fix(ln a), B' = fix(ln b - ln D), Λ = -(ln(F[i, j] / D[j]) + ln(F[j, i] / D[i])) / 2 rounded at 2^-44, stored as 6-byte
offsets from a per-block base in 8 x 8 tiles of each block's upper triangle (about 3 B per within-sample cell pair). Only the
diagonal is skipped. Scores are within ~1e-11 of the exact kernel's, and equal to R's memory mode.

Ranking: the big-grid kernel (kernel_big) on these keys, in ranges of buckets one after the other, each entry's bucket recomputed
at each pass (the same integer rank sums at any number of passes): as few passes as the memory budget allows (kernel.memory_passes),
at most 3 as R. Memory: the tiles (3 B per within-sample cell pair) plus 6-byte key slots for a passes-th of the pairs (one pass:
every pair and its 2-byte bucket id).
"""
import numba
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from llvmlite import ir
from numba import types
from numba.extending import intrinsic

from hypercom import buckets
from hypercom import kernel
from hypercom import kernel_big
from hypercom import kernel_cpu
from hypercom import screen_cpu

KEY_BITS = kernel.KEY_BITS
TILE = 8
TILE_BYTES = 6 * TILE * TILE
SLACK = 8
PANEL = 256
MARGIN = 1 << 20
PASSES = kernel.MEMORY_PASSES
LN2 = 0xB17217F7D1CF79AC
SIGN = np.uint64(1 << 63)
U64 = np.uint64


@intrinsic
def umul_shift(typingctx, a, b, s):
    """(a b) >> s of two uint64 in 128-bit arithmetic, truncated to 64 bits"""
    if a != types.uint64 or b != types.uint64 or s != types.uint64:
        return None

    def codegen(context, builder, signature, args):
        i128 = ir.IntType(128)
        p = builder.mul(builder.zext(args[0], i128), builder.zext(args[1], i128))
        return builder.trunc(builder.lshr(p, builder.zext(args[2], i128)), ir.IntType(64))

    return types.uint64(types.uint64, types.uint64, types.uint64), codegen


@intrinsic
def fix_total(typingctx, e, t):
    """(e LN2 + t + 2^11) >> 12 in signed 128-bit arithmetic (e int64, t uint64), as int64"""
    if e != types.int64 or t != types.uint64:
        return None

    def codegen(context, builder, signature, args):
        i128 = ir.IntType(128)
        v = builder.mul(builder.sext(args[0], i128), ir.Constant(i128, LN2))
        v = builder.add(v, builder.zext(args[1], i128))
        v = builder.add(v, ir.Constant(i128, 1 << 11))
        return builder.trunc(builder.ashr(v, ir.Constant(i128, 12)), ir.IntType(64))

    return types.int64(types.int64, types.uint64), codegen


@intrinsic
def clz64(typingctx, x):
    if x != types.uint64:
        return None

    def codegen(context, builder, signature, args):
        return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.uint64(types.uint64), codegen


@numba.njit(cache=True, error_model="numpy")
def fixlog52(x):
    """2^52 ln(x) of a positive finite double, rounded, from integers alone (R's f2::fixlog52, bit for bit)"""
    u = buckets.f64_bits(x)
    e = np.int64((u >> U64(52)) & U64(0x7FF))
    frac = u & ((U64(1) << U64(52)) - U64(1))
    if e == 0:
        sh = np.int64(clz64(frac)) - 11
        frac = (frac << U64(sh)) & ((U64(1) << U64(52)) - U64(1))
        e = 1 - sh
    y = ((U64(1) << U64(52)) | frac) << U64(10)
    f = U64(0)
    for k in range(54):
        y = umul_shift(y, y, U64(62))
        f = f << U64(1)
        if y >> U64(63):
            y = y >> U64(1)
            f = f | U64(1)
    t = umul_shift(f, U64(LN2), U64(54))

    return fix_total(e - 1023, t)


@numba.njit(cache=True, error_model="numpy")
def round_shift(v, sh):
    """v / 2^sh rounded half up (sh >= 0)"""
    if sh > 0:
        return (v + (np.int64(1) << np.int64(sh - 1))) >> np.int64(sh)
    return v


@numba.njit(cache=True, error_model="numpy")
def put48(buf, pos, v):
    for k in range(6):
        buf[pos + k] = np.uint8((v >> U64(8 * k)) & U64(0xFF))


@numba.njit(cache=True, error_model="numpy")
def get48(buf, pos):
    v = U64(0)
    for k in range(6):
        v |= U64(buf[pos + k]) << U64(8 * k)
    return np.int64(v)


@numba.njit(cache=True, error_model="numpy")
def tile_offset(i, j):
    """Byte offset in its block of entry (i, j) of a tile at or above the diagonal tiles (i // TILE <= j // TILE)"""
    I = i // TILE
    J = j // TILE
    return TILE_BYTES * (J * (J + 1) // 2 + I) + 6 * (TILE * (j % TILE) + i % TILE)


@numba.njit(cache=True, error_model="numpy")
def tile_value(buf, t0, i, j):
    """Λ - base of entry (i, j) of the block whose tiles start at t0 (below the diagonal tiles: its mirror)"""
    if i // TILE > j // TILE:
        return get48(buf, t0 + tile_offset(j, i))
    return get48(buf, t0 + tile_offset(i, j))


class Lambda:
    """Λ's tiles for the cells of a GridLayout: bytes, each block's base (int64) and byte offset, the cells' row sums D (layout
    order) and their logs, the key precision p and the within-sample entries"""

    def __init__(self, nbytes, base, toff, D, p, entries):
        self.bytes = nbytes
        self.base = base
        self.toff = toff
        self.D = D
        self.lD52 = fixlog_array(D)
        self.kD = np.array([round_shift(v, 52 - p) for v in self.lD52], dtype=np.int64)
        self.p = p
        self.entries = entries


@numba.njit(cache=True, error_model="numpy")
def fixlog_array(x):
    out = np.empty(len(x), dtype=np.int64)
    for k in range(len(x)):
        out[k] = fixlog52(x[k])
    return out


@numba.njit(parallel=True, cache=True, error_model="numpy")
def lambda_panel(A, C, Dn, j0, s, sh, pass_no, bs, buf, t0, tlo, thi, bad, wide):
    """Λ of the entries (i, j) of panel columns j0.. up to the end of j's diagonal tile: libm estimates (pass 0) or the tiles"""
    w = A.shape[1]
    sc = 2.0 ** (52 - sh)
    for jl in numba.prange(w):
        j = j0 + jl
        i1 = min(s, (j | (TILE - 1)) + 1)
        lo = np.int64(9223372036854775807)
        hi = np.int64(-9223372036854775807 - 1)
        for i in range(i1):
            if i == j:
                continue
            fij = A[i, jl] / Dn[j]
            fji = C[jl, i] / Dn[i]
            if pass_no == 0:
                if not (fij > 0) or not (fji > 0) or not np.isfinite(fij) or not np.isfinite(fji):
                    bad[jl] = True
                    continue
                v = np.int64(np.round(-0.5 * (np.log(fij) + np.log(fji)) * sc))
                lo = min(lo, v)
                hi = max(hi, v)
                continue
            lam = -round_shift(fixlog52(fij) + fixlog52(fji), sh + 1)
            d = lam - bs
            if d < 0 or (d >> 48) != 0:
                wide[jl] = True
            put48(buf, t0 + tile_offset(i, j), U64(d))
        if pass_no == 0:
            tlo[jl] = lo
            thi[jl] = hi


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
    numba.set_num_threads(threads)
    sh = 52 - p
    toff = np.zeros(len(layout.sizes), dtype=np.int64)
    total = 0
    for blk, s in enumerate(layout.sizes):
        T = (int(s) + TILE - 1) // TILE
        toff[blk] = total
        total += TILE_BYTES * (T * (T + 1) // 2)
    buf = np.zeros(total + SLACK, dtype=np.uint8)
    base = np.zeros(len(layout.sizes), dtype=np.int64)
    D = inf_mat.rs[layout.node_idx].astype(np.float64)
    for blk, s in enumerate(layout.sizes):
        s = int(s)
        if s < 2:
            continue
        m = layout.node_idx[layout.starts[blk]:layout.starts[blk] + s]
        Dn = np.ascontiguousarray(D[layout.starts[blk]:layout.starts[blk] + s])
        lo = np.iinfo(np.int64).max
        hi = np.iinfo(np.int64).min
        for pass_no in range(2):
            for j0 in range(0, s, PANEL):
                w = min(PANEL, s - j0)
                nrow = j0 + w
                A = np.ascontiguousarray(inf_mat.block(m[:nrow], m[j0:j0 + w]))
                C = np.ascontiguousarray(inf_mat.block(m[j0:j0 + w], m[:nrow]))
                tlo = np.zeros(w, dtype=np.int64)
                thi = np.zeros(w, dtype=np.int64)
                bad = np.zeros(w, dtype=np.bool_)
                wide = np.zeros(w, dtype=np.bool_)
                lambda_panel(A, C, Dn, j0, s, sh, pass_no, lo, buf, toff[blk], tlo, thi, bad, wide)
                if pass_no == 0:
                    if bad.any():
                        raise ValueError("memory mode: cells of one sample are not connected in the hypergraph (influence 0); use the "
                                         "exact kernels (give more memory)")
                    lo = min(lo, int(tlo.min()))
                    hi = max(hi, int(thi.max()))
                elif wide.any():
                    raise ValueError("memory mode: an entry of lambda left its block's 48-bit range")
            if pass_no == 0:
                if lo > hi:
                    lo = hi = 0
                lo -= MARGIN
                if (hi + MARGIN - lo) >> 48:
                    raise ValueError("memory mode: the influence values of a sample span too wide a range for its 48-bit keys; use the "
                                     "exact kernels (give more memory)")
        base[blk] = lo

    return Lambda(buf, base, toff, D, p, kernel.cell_pairs(layout.sizes))


def check_connected(inf_mat, exact):
    """Stop unless the hypergraph of a factored influence matrix is connected (memory mode cannot take the log of influence 0)"""
    H = scipy.sparse.csr_matrix(inf_mat.H)
    N, E = H.shape
    G = scipy.sparse.bmat([[None, H], [H.T, None]])
    n_comp, label = scipy.sparse.csgraph.connected_components(G, directed=False)
    label = label[:N]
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


@numba.njit(cache=True, error_model="numpy")
def grid_keys(lam, row_sample, a, b, net, sh, base, lD52, kD, c1, c2):
    """Per-cell key parts of a grid: key(i, j) = c1[i] + c2[j] + sgn Λ'[i, j] (Λ' = Λ - base); sgn is -1 for the network grid"""
    n = len(row_sample)
    for k in range(n):
        blk = row_sample[k]
        if net:
            c1[k] = 0
            c2[k] = kD[k] - base[blk]
        else:
            c1[k] = round_shift(fixlog52(a[k]), sh)
            c2[k] = round_shift(fixlog52(b[k]) - lD52[k], sh) + base[blk]


def key_parts_of(layout):
    """A function giving a grid's per-cell key parts c1, c2 (grid_keys) from net, a and b, for the layout's tiles"""
    lam = layout.lam
    n = layout.n
    sh = 52 - lam.p

    def key_parts(net, a, b):
        c1 = np.empty(n, dtype=np.int64)
        c2 = np.empty(n, dtype=np.int64)
        grid_keys(lam.bytes, layout.row_sample, a, b, net, sh, lam.base, lam.lD52, lam.kD, c1, c2)
        return c1, c2

    return key_parts


def score_grids_lambda(layout, A, B, lig, rec, threads, backend="cpu"):
    """Score many grids in memory mode; sender and receiver cell x grid arrays in layout order

    The keys of each grid (grid_keys, then Λ's tiles) are ranked by the big-grid kernel in the layout's passes (kernel.memory_passes:
    as few as the memory budget allows; PASSES when not set), or on the GPU (kernel_gpu)."""
    if any(l >= 0 for l in lig):
        check_tiles(A, B, layout.lam.entries)
    if backend == "gpu":
        from hypercom import kernel_gpu
        return kernel_gpu.score_grids_gpu(layout, A, B, lig, rec, threads, key_parts_of(layout))
    passes = PASSES if layout.passes is None else layout.passes
    (row_sum, row_cnt, col_sum, col_cnt), K = kernel_big.rank_grids_lambda(layout, A, B, lig, rec, threads, passes, key_parts_of(layout))
    denom = (K - 1).astype(np.float64)[:, None]

    return kernel_cpu.rank_mean(row_sum, row_cnt, denom).T.copy(), kernel_cpu.rank_mean(col_sum, col_cnt, denom).T.copy()


def screen_lambda(layout, A, B, lig, rec, threads, backend="cpu"):
    """Bound the sender and receiver scores of many grids in memory mode; four cell x grid arrays in layout order"""
    check_tiles(A, B, layout.lam.entries)
    key_parts = key_parts_of(layout)
    if backend == "gpu":
        from hypercom import kernel_gpu
        return kernel_gpu.screen_grids_gpu(layout, A, B, lig, rec, threads, key_parts)
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)

    def sources(g):
        c1, c2 = key_parts(False, At[lig[g]], Bc[rec[g]])
        return kernel_big.KeySource(layout, c1=c1, c2=c2)

    out = screen_cpu.screen_chunked(layout, sources, len(lig), threads)

    return {k: np.ascontiguousarray(v.T) for k, v in zip(["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"], out)}
