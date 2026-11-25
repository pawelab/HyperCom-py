"""Memory mode: log-domain integer keys of grid entries, Λ = -ln F of the within-sample blocks in tiles, and the kernels on them

As the R package's src/f2.h, the memory-mode parts of src/influence.cpp, src/score_grids.cpp and src/screen_grids.cpp. A key
orders ln(a b / F) as an integer made from integers only (fixlog52: 2^52 ln x by 54 squarings of the mantissa, 128-bit products),
so it has R's bits on every computer: a grid entry's key is A[i] + B'[j] + Λ[i, j] (the network grid: ln D[j] - Λ[i, j], the order
of F), A = fix(ln a), B' = fix(ln b - ln D), Λ = -(ln(F[i, j] / D[j]) + ln(F[j, i] / D[i])) / 2 rounded at 2^-44, stored as 6-byte
offsets from a per-block base in 8 x 8 tiles of each block's upper triangle (about 3 B per within-sample cell pair). Only the
diagonal is skipped. Scores are within ~1e-11 of the exact kernel's, and equal to R's memory mode.

Ranking: entries go to the value buckets of a key sample (buckets.make_buckets); buckets are cut into PASSES ranges of about equal
entries, and each range's keys are placed with their entries' positions, each bucket radix-sorted and walked: an entry's min rank is
the position of the first key equal to its own (the same integer rank sums at any number of passes). Memory: the tiles (3 B per
within-sample cell pair) plus 12 B per key of one range, a sixth of them (~2.25 B per pair, as R's 6-byte keys over 3 passes).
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
from hypercom import kernel_cpu
from hypercom import screen_cpu

KEY_BITS = kernel.KEY_BITS
TILE = 8
TILE_BYTES = 6 * TILE * TILE
SLACK = 8
PANEL = 256
MARGIN = 1 << 20
PASSES = 6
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


@numba.njit(cache=True, error_model="numpy")
def lam_key(buf, toff, starts, blk, ii, jj, c1, c2, sgn):
    st = starts[blk]
    v = c1[st + ii] + c2[st + jj] + sgn * tile_value(buf, toff[blk], ii, jj)
    return U64(v) ^ SIGN


@numba.njit(cache=True, error_model="numpy")
def lam_sample_one(buf, toff, sizes, starts, c1, c2, sgn, step, sfirst, k):
    blk = np.searchsorted(sfirst, k, side="right") - 1
    s = sizes[blk]
    q = (k - sfirst[blk]) * step
    jj = q // s
    ii = q - jj * s
    if ii == jj:
        return U64(0)
    return lam_key(buf, toff, starts, blk, ii, jj, c1, c2, sgn)


@numba.njit(cache=True, error_model="numpy")
def lam_count_rows(buf, toff, sizes, starts, row_sample, c1, c2, sgn, r0, r1, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb,
                   ids, cnt, store_ids, offsets):
    for cell in range(r0, r1):
        blk = row_sample[cell]
        s = sizes[blk]
        ii = cell - starts[blk]
        base = offsets[blk] + ii * s
        for jj in range(s):
            if ii == jj:
                if store_ids:
                    ids[base + jj] = buckets.SKIP
                continue
            d = buckets.locate(lam_key(buf, toff, starts, blk, ii, jj, c1, c2, sgn), lo, cshift, mask, ncoarse, cell_base, cell_shift,
                                  nb)
            cnt[d] += 1
            if store_ids:
                ids[base + jj] = d


@numba.njit(parallel=True, cache=True, error_model="numpy")
def lam_buckets(buf, toff, sizes, starts, row_sample, c1, c2, sgn, step, nchunks, cell_base, cell_shift, ids, cnt, store_ids, offsets,
                nb_target):
    """Sample the keys, make the bucket table and count each chunk's entries per bucket (ids stored for screening)"""
    n = len(row_sample)
    sfirst = buckets.sample_count(sizes, step)
    ns = sfirst[-1]
    skeys = np.empty(ns + 1, dtype=np.uint64)
    for ch in numba.prange(nchunks):
        for k in range(ns * ch // nchunks, ns * (ch + 1) // nchunks):
            skeys[k] = lam_sample_one(buf, toff, sizes, starts, c1, c2, sgn, step, sfirst, k)
    lo, cshift, mask, ncoarse, nb = buckets.make_buckets(skeys, ns, cell_base, cell_shift, nb_target, buckets.IDS_MAX)
    for ch in numba.prange(nchunks):
        cnt[ch, :nb + 2] = 0
        lam_count_rows(buf, toff, sizes, starts, row_sample, c1, c2, sgn, n * ch // nchunks, n * (ch + 1) // nchunks, lo, cshift, mask,
                       ncoarse, cell_base, cell_shift, nb, ids, cnt[ch], store_ids, offsets)

    return lo, cshift, mask, ncoarse, nb


@numba.njit(parallel=True, cache=True, error_model="numpy")
def lam_rank_range(buf, toff, sizes, starts, offsets, row_sample, c1, c2, sgn, nchunks, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb,
                   d0, d1, cnt, start, pool, idx, rs, cs):
    """One pass: place the keys of buckets [d0, d1) with their entries' positions, sort each bucket and walk it, adding each entry's
    min rank to its row and column (per chunk of threads: rs, cs)"""
    n = len(row_sample)
    p0 = start[d0]
    m = d1 - d0
    pos = np.empty((nchunks, m), dtype=np.int64)
    for d in range(d0, d1):
        x = start[d] - p0
        for ch in range(nchunks):
            pos[ch, d - d0] = x
            x += cnt[ch, d]
    for ch in numba.prange(nchunks):
        for cell in range(n * ch // nchunks, n * (ch + 1) // nchunks):
            blk = row_sample[cell]
            s = sizes[blk]
            ii = cell - starts[blk]
            base = offsets[blk] + ii * s
            for jj in range(s):
                if ii == jj:
                    continue
                key = lam_key(buf, toff, starts, blk, ii, jj, c1, c2, sgn)
                d = buckets.locate(key, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)
                if d >= d0 and d < d1:
                    q = pos[ch, d - d0]
                    pool[q] = key
                    idx[q] = base + jj
                    pos[ch, d - d0] = q + 1
    local = start[d0:d1 + 1] - p0
    total = local[m]
    for ch in numba.prange(nchunks):
        a = np.searchsorted(local, total * ch // nchunks, side="right") - 1
        b = np.searchsorted(local, total * (ch + 1) // nchunks, side="right") - 1 if ch < nchunks - 1 else m
        a = 0 if ch == 0 else a
        kernel_cpu.sort_pairs_radix(pool, idx, local, a, b)
        kernel_cpu.walk_buckets(pool, idx, local, a, b, offsets, sizes, starts, rs[ch], cs[ch], p0)


def score_grids_lambda(layout, A, B, lig, rec, threads):
    """Score many grids in memory mode; sender and receiver cell x grid arrays in layout order"""
    lam = layout.lam
    n = layout.n
    G = len(lig)
    sender = np.empty((n, G))
    receiver = np.empty((n, G))
    if any(l >= 0 for l in lig):
        check_tiles(A, B, lam.entries)
    numba.set_num_threads(threads)
    nchunks = max(1, min(threads, n))
    sh = 52 - lam.p
    step = buckets.sample_step(layout.total)
    cell_base = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cell_shift = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cnt = np.empty((nchunks, buckets.IDS_MAX + 2), dtype=np.int64)
    ids = np.empty(1, dtype=np.uint16)
    c1 = np.empty(n, dtype=np.int64)
    c2 = np.empty(n, dtype=np.int64)
    counts = (layout.sizes - 1)[layout.row_sample]
    for g in range(G):
        net = lig[g] < 0
        a = np.ones(n) if net else np.ascontiguousarray(A[:, lig[g]])
        b = np.ones(n) if net else np.ascontiguousarray(B[rec[g], :])
        grid_keys(lam.bytes, layout.row_sample, a, b, net, sh, lam.base, lam.lD52, lam.kD, c1, c2)
        sgn = -1 if net else 1
        lo, cshift, mask, ncoarse, nb = lam_buckets(lam.bytes, lam.toff, layout.sizes, layout.starts, layout.row_sample, c1, c2, sgn,
                                                    step, nchunks, cell_base, cell_shift, ids, cnt, False, layout.offsets,
                                                    kernel_cpu.BIG_TARGET)
        start = np.zeros(nb + 3, dtype=np.int64)
        start[1:] = np.cumsum(cnt[:, :nb + 2].sum(axis=0))
        K = int(start[-1])
        rs = np.zeros((nchunks, n), dtype=np.int64)
        cs = np.zeros((nchunks, n), dtype=np.int64)
        cuts = np.searchsorted(start, [K * p // PASSES for p in range(1, PASSES)], side="left")
        edges = np.unique(np.concatenate([[0], np.minimum(cuts, nb + 2), [nb + 2]]))
        biggest = int(max(start[edges[k + 1]] - start[edges[k]] for k in range(len(edges) - 1)))
        pool = np.empty(max(biggest, 1), dtype=np.uint64)
        idx = np.empty(max(biggest, 1), dtype=np.uint32 if layout.total < 2 ** 32 else np.int64)
        for k in range(len(edges) - 1):
            d0, d1 = int(edges[k]), int(edges[k + 1])
            if start[d1] > start[d0]:
                lam_rank_range(lam.bytes, lam.toff, layout.sizes, layout.starts, layout.offsets, layout.row_sample, c1, c2, sgn, nchunks, lo,
                               cshift, mask, ncoarse, cell_base, cell_shift, nb, d0, d1, cnt, start, pool, idx, rs, cs)
        del pool, idx
        row_sum = rs.sum(axis=0)
        col_sum = cs
        denom = np.float64(K - 1)
        sender[:, g] = kernel_cpu.rank_mean(row_sum, counts, denom)
        receiver[:, g] = kernel_cpu.rank_mean(col_sum.sum(axis=0), counts, denom)

    return sender, receiver


def screen_lambda(layout, A, B, lig, rec, threads):
    """Bound the sender and receiver scores of many grids in memory mode; four cell x grid arrays in layout order"""
    lam = layout.lam
    n = layout.n
    G = len(lig)
    check_tiles(A, B, lam.entries)
    out = {k: np.empty((G, n)) for k in ["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"]}
    numba.set_num_threads(threads)
    nchunks = max(1, min(threads, n))
    sh = 52 - lam.p
    step = buckets.sample_step(layout.total)
    cell_base = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cell_shift = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cnt = np.empty((nchunks, buckets.IDS_MAX + 2), dtype=np.int64)
    ids = np.empty(layout.total, dtype=np.uint16)
    c1 = np.empty(n, dtype=np.int64)
    c2 = np.empty(n, dtype=np.int64)
    for g in range(G):
        a = np.ascontiguousarray(A[:, lig[g]])
        b = np.ascontiguousarray(B[rec[g], :])
        grid_keys(lam.bytes, layout.row_sample, a, b, False, sh, lam.base, lam.lD52, lam.kD, c1, c2)
        lo, cshift, mask, ncoarse, nb = lam_buckets(lam.bytes, lam.toff, layout.sizes, layout.starts, layout.row_sample, c1, c2, 1, step,
                                                    nchunks, cell_base, cell_shift, ids, cnt, True, layout.offsets, buckets.NB_TARGET)
        start = np.zeros(nb + 3, dtype=np.int64)
        start[1:] = np.cumsum(cnt[:, :nb + 2].sum(axis=0))
        denom = np.float64(start[nb + 2]) - 1.0
        row_lo = np.empty(n, dtype=np.int64)
        row_hi = np.empty(n, dtype=np.int64)
        row_cnt = np.empty(n, dtype=np.int64)
        col3 = np.zeros(3 * n, dtype=np.int64)
        screen_cpu.sum_rows(layout.offsets, layout.sizes, layout.starts, layout.row_sample, ids, start, 0, n, row_lo, row_hi, row_cnt, col3)
        screen_cpu.write_bounds(row_lo, row_hi, row_cnt, col3, layout.sizes, layout.row_sample, denom, out["sender_lo"][g],
                                out["sender_hi"][g], out["receiver_lo"][g], out["receiver_hi"][g], 0, n)

    return {k: np.ascontiguousarray(v.T) for k, v in out.items()}
