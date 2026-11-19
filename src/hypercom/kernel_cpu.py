"""Grid kernel on the CPU: exact min ranks of a cell x cell grid and each cell's mean rank as sender and receiver

For a ligand l and one receptor subunit r the grid is Q[i, j] = (F[i, l] * F[r, j]) / F[i, j] over the cells of one sample (F
the influence matrix; Q = F for the network score). The diagonal, zeros and NaN are skipped. The K remaining entries of all samples
are ranked together, percent rank (min rank - 1) / (K - 1); a cell's sender score is the mean over its row, its receiver score the
mean over its column.

Pass 1 writes Q (NaN for skipped entries) and numpy sorts it in place (NaN last; numpy's SIMD sort, ~7 ns per entry, where argsort
takes 80-150). Pass 2 recomputes each entry's Q from the blocks and finds its min rank (the number of smaller values) in the sorted
array through a two-level bucket table on the values' order-preserving integer keys: equal-width buckets, and a finer table inside
each bucket of more than WINDOW values (values crowd into few equal-width buckets). The WINDOW values from the bucket's start are
compared without branches (values past the bucket are larger; equal values add nothing), and a larger bucket is binary searched. A plain binary search waits on ~20 dependent loads per entry (~90 ns).
Ranks are summed per row and column in int64: exact and independent of summation order, so every thread count and the GPU give the
same scores. Memory: 8 B per entry for Q beside the 8 B of the influence blocks, plus about 3 B per entry of tables. A grid
of at least BIG_GRID entries is sorted on all threads (sorted_parallel: value ranges from a sample, scattered and sorted side by
side) and its tables built in parallel; numpy's sort and the table build are otherwise one thread per grid.
"""
import concurrent.futures

import numba
import numpy as np
from llvmlite import ir
from numba import types
from numba.extending import intrinsic

WINDOW = 8
LEVEL1 = 8
LEVEL2 = 4
SIGN = np.uint64(1 << 63)
ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
BIG_GRID = 1 << 20


def fill_q_impl(blocks, offsets, sizes, starts, row_sample, a, b, net, q):
    n = len(row_sample)
    for c in numba.prange(n):
        s = row_sample[c]
        m = sizes[s]
        i = c - starts[s]
        base = offsets[s] + i * m
        ai = a[c]
        for j in range(m):
            f = blocks[base + j]
            if net:
                v = f
            else:
                v = (ai * b[starts[s] + j]) / f
            if i == j or v == 0 or np.isnan(v):
                v = np.nan
            q[base + j] = v


@intrinsic
def f64_bits(typingctx, x):
    """The bits of a float64 as a uint64, in a register (a one-element buffer would be hoisted out of a prange and shared)"""
    if x != types.float64:
        return None

    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], ir.IntType(64))

    return types.uint64(types.float64), codegen


def lower_bound(v, lo, n, x):
    if n == 0:
        return lo
    base = lo
    while n > 1:
        half = n >> 1
        base += half * (v[base + half] < x)
        n -= half

    return base + (v[base] < x)


def order_key(u):
    if u & SIGN:
        return u ^ ALL
    return u | SIGN


def bucket_starts(qbits, lo, hi, kbase, shift, nb, out, o):
    t = lo
    for bkt in range(nb + 1):
        while t < hi and np.int64((order_key(qbits[t]) - kbase) >> shift) < bkt:
            t += 1
        out[o + bkt] = t

    return None


def build_tables(qbits, K, kmin, shift1, nb1, window, per2):
    start1 = np.empty(nb1 + 1, dtype=np.int64)
    bucket_starts(qbits, 0, K, kmin, np.uint64(shift1), nb1, start1, 0)
    off = np.full(nb1, -1, dtype=np.int64)
    sh2 = np.zeros(nb1, dtype=np.int64)
    total = 0
    for c in range(nb1):
        size = start1[c + 1] - start1[c]
        if size > window and shift1 > 0:
            tb2 = 0
            while tb2 < shift1 and (np.int64(1) << tb2) * per2 < size:
                tb2 += 1
            off[c] = total
            sh2[c] = shift1 - tb2
            total += (np.int64(1) << tb2) + 1
    start2 = np.empty(max(total, 1), dtype=np.int64)
    for c in range(nb1):
        if off[c] >= 0:
            kbase = kmin + (np.uint64(c) << np.uint64(shift1))
            nb2 = np.int64(1) << (shift1 - sh2[c])
            bucket_starts(qbits, start1[c], start1[c + 1], kbase, np.uint64(sh2[c]), nb2, start2, off[c])

    return start1, off, sh2, start2


def sum_ranks_impl(blocks, offsets, sizes, starts, row_sample, a, b, net, sorted_q, start1, off, sh2, start2, kmin, shift1, nchunks,
                   row_sum, row_cnt, col_sum, col_cnt):
    n = len(row_sample)
    sh = np.uint64(shift1)
    for ch in numba.prange(nchunks):
        c0 = ch * n // nchunks
        c1 = (ch + 1) * n // nchunks
        for c in range(c0, c1):
            s = row_sample[c]
            m = sizes[s]
            i = c - starts[s]
            base = offsets[s] + i * m
            ai = a[c]
            rsum = 0
            rcnt = 0
            for j in range(m):
                f = blocks[base + j]
                if net:
                    v = f
                else:
                    v = (ai * b[starts[s] + j]) / f
                if i == j or v == 0 or np.isnan(v):
                    continue
                d = order_key(f64_bits(v)) - kmin
                cc = np.int64(d >> sh)
                lo = start1[cc]
                hi = start1[cc + 1]
                o = off[cc]
                if o >= 0:
                    sub = o + np.int64((d - (np.uint64(cc) << sh)) >> np.uint64(sh2[cc]))
                    lo = start2[sub]
                    hi = start2[sub + 1]
                if hi - lo <= WINDOW:
                    k = lo
                    for t in range(WINDOW):
                        k += sorted_q[lo + t] < v
                else:
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if sorted_q[mid] < v:
                            lo = mid + 1
                        else:
                            hi = mid
                    k = lo
                rsum += k
                rcnt += 1
                col_sum[ch, starts[s] + j] += k
                col_cnt[ch, starts[s] + j] += 1
            row_sum[c] = rsum
            row_cnt[c] = rcnt


def upper_bound(v, n, x):
    if n == 0:
        return 0
    base = 0
    while n > 1:
        half = n >> 1
        base += half * (v[base + half] <= x)
        n -= half

    return base + (v[base] <= x)


def sample_q(blocks, offsets, sizes, starts, row_sample, a, b, net, stride, out):
    n_out = 0
    total = offsets[-1] + sizes[-1] * sizes[-1]
    s = 0
    for p in range(0, total, stride):
        while s + 1 < len(offsets) and p >= offsets[s + 1]:
            s += 1
        m = sizes[s]
        i = (p - offsets[s]) // m
        j = (p - offsets[s]) - i * m
        f = blocks[p]
        if net:
            v = f
        else:
            v = (a[starts[s] + i] * b[starts[s] + j]) / f
        if i == j or v == 0 or np.isnan(v):
            continue
        out[n_out] = v
        n_out += 1

    return n_out


def count_parts(blocks, offsets, sizes, starts, row_sample, a, b, net, splitters, nchunks, counts):
    n = len(row_sample)
    P = len(splitters)
    for ch in numba.prange(nchunks):
        c0 = ch * n // nchunks
        c1 = (ch + 1) * n // nchunks
        for c in range(c0, c1):
            s = row_sample[c]
            m = sizes[s]
            i = c - starts[s]
            base = offsets[s] + i * m
            ai = a[c]
            for j in range(m):
                f = blocks[base + j]
                if net:
                    v = f
                else:
                    v = (ai * b[starts[s] + j]) / f
                if i == j or v == 0 or np.isnan(v):
                    continue
                counts[ch, upper_bound(splitters, P, v)] += 1


def scatter_parts(blocks, offsets, sizes, starts, row_sample, a, b, net, splitters, nchunks, pos, out):
    n = len(row_sample)
    P = len(splitters)
    for ch in numba.prange(nchunks):
        at = pos[ch].copy()
        c0 = ch * n // nchunks
        c1 = (ch + 1) * n // nchunks
        for c in range(c0, c1):
            s = row_sample[c]
            m = sizes[s]
            i = c - starts[s]
            base = offsets[s] + i * m
            ai = a[c]
            for j in range(m):
                f = blocks[base + j]
                if net:
                    v = f
                else:
                    v = (ai * b[starts[s] + j]) / f
                if i == j or v == 0 or np.isnan(v):
                    continue
                p = upper_bound(splitters, P, v)
                out[at[p]] = v
                at[p] += 1


def coarse_of(qbits, t, kmin, shift1):
    return np.int64((order_key(qbits[t]) - kmin) >> np.uint64(shift1))


def sub_of(qbits, t, c, kmin, shift1, s2):
    d = order_key(qbits[t]) - kmin

    return np.int64((d - (np.uint64(c) << np.uint64(shift1))) >> np.uint64(s2))


def build_tables_par(qbits, K, kmin, shift1, nb1, window, per2, nchunks):
    start1 = np.empty(nb1 + 1, dtype=np.int64)
    for ch in numba.prange(nchunks):
        t0 = ch * K // nchunks
        t1 = (ch + 1) * K // nchunks
        for t in range(t0, t1):
            ct = coarse_of(qbits, t, kmin, shift1)
            first = 0 if t == 0 else coarse_of(qbits, t - 1, kmin, shift1) + 1
            for bkt in range(first, ct + 1):
                start1[bkt] = t
    for bkt in range(coarse_of(qbits, K - 1, kmin, shift1) + 1, nb1 + 1):
        start1[bkt] = K
    off = np.full(nb1, -1, dtype=np.int64)
    sh2 = np.zeros(nb1, dtype=np.int64)
    total = 0
    for c in range(nb1):
        size = start1[c + 1] - start1[c]
        if size > window and shift1 > 0:
            tb2 = 0
            while tb2 < shift1 and (np.int64(1) << tb2) * per2 < size:
                tb2 += 1
            off[c] = total
            sh2[c] = shift1 - tb2
            total += (np.int64(1) << tb2) + 1
    start2 = np.empty(max(total, 1), dtype=np.int64)
    for ch in numba.prange(nchunks):
        t0 = ch * K // nchunks
        t1 = (ch + 1) * K // nchunks
        for t in range(t0, t1):
            c = coarse_of(qbits, t, kmin, shift1)
            o = off[c]
            if o < 0:
                continue
            st = sub_of(qbits, t, c, kmin, shift1, sh2[c])
            first = 0 if t == start1[c] else sub_of(qbits, t - 1, c, kmin, shift1, sh2[c]) + 1
            for bkt in range(first, st + 1):
                start2[o + bkt] = t
            if t == start1[c + 1] - 1:
                nb2 = np.int64(1) << (shift1 - sh2[c])
                for bkt in range(st + 1, nb2 + 1):
                    start2[o + bkt] = start1[c + 1]

    return start1, off, sh2, start2


fill_q_one = numba.njit(nogil=True, cache=True, error_model="numpy")(fill_q_impl)
lower_bound = numba.njit(cache=True, error_model="numpy")(lower_bound)
order_key = numba.njit(inline="always", cache=True, error_model="numpy")(order_key)
bucket_starts = numba.njit(nogil=True, cache=True, error_model="numpy")(bucket_starts)
build_tables = numba.njit(nogil=True, cache=True, error_model="numpy")(build_tables)
sum_ranks_par = numba.njit(parallel=True, cache=True, error_model="numpy")(sum_ranks_impl)
# Not cached: numba keys its cache by the Python function, so two cached dispatchers of sum_ranks_impl share cache files and the
# parallel one could load the one-thread build (a 1.6e8-entry grid took 29 s on 1 and on 16 threads).
sum_ranks_one = numba.njit(nogil=True, error_model="numpy")(sum_ranks_impl)
upper_bound = numba.njit(inline="always", cache=True, error_model="numpy")(upper_bound)
sample_q = numba.njit(cache=True, error_model="numpy")(sample_q)
count_parts = numba.njit(parallel=True, cache=True, error_model="numpy")(count_parts)
scatter_parts = numba.njit(parallel=True, cache=True, error_model="numpy")(scatter_parts)
coarse_of = numba.njit(inline="always", cache=True, error_model="numpy")(coarse_of)
sub_of = numba.njit(inline="always", cache=True, error_model="numpy")(sub_of)
build_tables_par = numba.njit(parallel=True, cache=True, error_model="numpy")(build_tables_par)


def make_tables(q, K, nchunks=1):
    qbits = q.view(np.uint64)
    if K == 0:
        one = np.zeros(2, dtype=np.int64)
        return one, np.full(1, -1, dtype=np.int64), np.zeros(1, dtype=np.int64), one, np.uint64(0), 0
    kmin = int(order_key(qbits[0]))
    span = int(order_key(qbits[K - 1])) - kmin
    tb1 = max(1, int(np.ceil(np.log2(max(2, K / LEVEL1)))))
    shift1 = max(0, span.bit_length() - tb1)
    nb1 = (span >> shift1) + 1
    if nchunks > 1:
        start1, off, sh2, start2 = build_tables_par(qbits, K, np.uint64(kmin), shift1, nb1, WINDOW, LEVEL2, nchunks)
    else:
        start1, off, sh2, start2 = build_tables(qbits, K, np.uint64(kmin), shift1, nb1, WINDOW, LEVEL2)

    return start1, off, sh2, start2, np.uint64(kmin), shift1


def sorted_parallel(layout, a, b, net, threads, nchunks):
    """Sort a grid's valid values on several threads

    `sorted_parallel` returns the sorted valid Q values of a grid (NaN-padded by WINDOW) and their number K

    This function samples every stride-th entry, picks PARTS - 1 value splitters from the sorted sample, counts and scatters every
    valid entry into its value range (Q recomputed from the blocks each pass, so no unsorted copy is kept) and sorts the ranges side
    by side with numpy (largest first). Equal values share a range, so the ranges concatenate to the sorted values.

    Args:
        layout: A GridLayout
        a, b, net: As for rank_grid
        threads: An integer number of threads
        nchunks: An integer number of row chunks for the counting and scattering passes
    Returns:
        A tuple of the sorted float64 array (length K + WINDOW) and K
    """
    args = (layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, a, b, net)
    parts = threads * 8
    stride = max(1, layout.total // (parts * 256))
    sample = np.empty(layout.total // stride + 1, dtype=np.float64)
    n_sample = sample_q(*args, stride, sample)
    sample = np.sort(sample[:n_sample])
    if n_sample > 0:
        splitters = np.ascontiguousarray(sample[(np.arange(1, parts) * n_sample) // parts])
    else:
        splitters = np.zeros(1, dtype=np.float64)
    counts = np.zeros((nchunks, len(splitters) + 1), dtype=np.int64)
    count_parts(*args, splitters, nchunks, counts)
    per_part = counts.sum(axis=0)
    K = int(per_part.sum())
    part_start = np.concatenate([[0], np.cumsum(per_part)])
    pos = part_start[:-1][None, :] + np.cumsum(counts, axis=0) - counts
    out = np.empty(K + WINDOW, dtype=np.float64)
    out[K:] = np.nan
    scatter_parts(*args, splitters, nchunks, np.ascontiguousarray(pos), out)
    order = np.argsort(-per_part, kind="stable")
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(lambda p: out[part_start[p]:part_start[p + 1]].sort(), order[per_part[order] > 1]))

    return out, K


def rank_grid(layout, a, b, net, threads, q=None):
    """Score one grid on the CPU

    `rank_grid` returns the sender and receiver scores of one cell x cell grid

    This function takes a grid layout, the ligand column a and receptor row b of the influence matrix over the layout's cells, and
    ranks the grid's within-sample entries exactly. With threads > 1 the values are sorted by sorted_parallel and the tables and the
    rank pass run on all threads (one big grid at a time); with 1 thread Q is written, sorted in place and ranked on that thread
    (small grids side by side).

    Args:
        layout: A GridLayout from score.make_layout
        a: A float64 array of F[cell, ligand] in layout order
        b: A float64 array of F[receptor, cell] in layout order
        net: A boolean, True for the network score (Q = F)
        threads: An integer number of threads; 1 runs without numba's thread pool (for grids scored side by side)
        q: A float64 work array of the layout's size + WINDOW for threads = 1, or None to allocate one
    Returns:
        A tuple of two float64 arrays, sender and receiver, in layout order
    """
    n = layout.n
    nchunks = min(threads * 4, n) if threads > 1 else 1
    if threads > 1:
        q, K = sorted_parallel(layout, a, b, net, threads, nchunks)
    else:
        if q is None:
            q = np.empty(layout.total + WINDOW, dtype=np.float64)
        q[layout.total:] = np.nan
        fill_q_one(layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, a, b, net, q)
        q.sort()
        K = int(np.searchsorted(q, np.nan, side="left"))
    start1, off, sh2, start2, kmin, shift1 = make_tables(q, K, nchunks)

    row_sum = np.zeros(n, dtype=np.int64)
    row_cnt = np.zeros(n, dtype=np.int64)
    col_sum = np.zeros((nchunks, n), dtype=np.int64)
    col_cnt = np.zeros((nchunks, n), dtype=np.int64)
    if threads > 1:
        sum_ranks_par(layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, a, b, net, q, start1, off, sh2, start2, kmin, shift1, nchunks,
                      row_sum, row_cnt, col_sum, col_cnt)
    else:
        sum_ranks_one(layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, a, b, net, q, start1, off, sh2, start2, kmin, shift1, nchunks,
                      row_sum, row_cnt, col_sum, col_cnt)

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.float64(K - 1)
        sender = row_sum / denom / row_cnt
        receiver = col_sum.sum(axis=0) / denom / col_cnt.sum(axis=0)

    return sender, receiver


def score_grids_cpu(layout, A, B, lig, rec, threads):
    """Score many grids on the CPU

    `score_grids_cpu` returns the sender and receiver scores of a list of grids

    This function takes a grid layout, the ligand columns A and receptor rows B of the influence matrix and the column of A and row
    of B of each grid (-1 for the network score) and scores every grid. Grids of at least BIG_GRID entries use all threads one at a
    time; smaller grids run side by side, one per thread.

    Args:
        layout: A GridLayout from score.make_layout
        A: A float64 cell x ligand array in layout order
        B: A float64 receptor x cell array in layout order
        lig: An integer array of the column of A of each grid, -1 for the network score
        rec: An integer array of the row of B of each grid, -1 for the network score
        threads: An integer number of threads
    Returns:
        A tuple of two float64 cell x grid arrays, sender and receiver, in layout order
    """
    n_grids = len(lig)
    sender = np.empty((layout.n, n_grids), dtype=np.float64)
    receiver = np.empty((layout.n, n_grids), dtype=np.float64)
    numba.set_num_threads(threads)

    def grid_inputs(k):
        net = lig[k] < 0
        a = np.ones(layout.n) if net else np.ascontiguousarray(A[:, lig[k]])
        b = np.ones(layout.n) if net else np.ascontiguousarray(B[rec[k], :])
        return a, b, net

    if threads == 1 or layout.total >= BIG_GRID:
        q = np.empty(layout.total + WINDOW, dtype=np.float64) if threads == 1 else None
        for k in range(n_grids):
            a, b, net = grid_inputs(k)
            sender[:, k], receiver[:, k] = rank_grid(layout, a, b, net, threads, q)
    else:
        def work(ks):
            q = np.empty(layout.total + WINDOW, dtype=np.float64)
            for k in ks:
                a, b, net = grid_inputs(k)
                sender[:, k], receiver[:, k] = rank_grid(layout, a, b, net, 1, q)
        parts = [range(t, n_grids, threads) for t in range(threads)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            for f in [pool.submit(work, ks) for ks in parts]:
                f.result()

    return sender, receiver
