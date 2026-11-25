"""Grid kernel on the CPU: exact min ranks of a cell x cell grid and each cell's mean rank as sender and receiver

For a ligand l and one receptor subunit r the grid is Q[i, j] = (F[i, l] * F[r, j]) / F[i, j] over the cells of one sample (F
the influence matrix; Q = F for the network score). The diagonal, zeros and NaN are skipped. The K remaining entries of all samples
are ranked together, percent rank (min rank - 1) / (K - 1); a cell's sender score is the mean over its row, its receiver score the
mean over its column, each as its exact integer rank sum divided once (rank_mean), as the R package does (src/grid_sums.h).

As R's kernel ranks them: each entry's order-preserving key goes to a value bucket of a key sample (buckets.make_buckets), the
buckets are counted, the keys placed by bucket and each bucket sorted; an entry's min rank - 1 is the position of the first key of
its bucket not below its own. Any partition of the keys in order gives the same ranks, so the scores do not depend on the buckets
or the threads. Q is recomputed in each pass instead of stored. Small grids run here, one per thread, each with its own buffers
(BUDGET bytes in all): keys are placed with their cells, so walking each sorted bucket gives every entry its rank (16 B per entry).
Bigger grids run one at a time on all threads in kernel_big, R's team kernel.
"""
import numba
import numpy as np

from hypercom import buckets, kernel_big
from hypercom.buckets import COARSE_BITS, IDS_MAX, U64, locate, make_buckets, sample_count, sample_step, sortable_key

BUDGET = 1 << 30
SIDE_BY_SIDE = 64 << 20
SMALL_BUCKET = 48


def rank_mean(rank_sum, count, denom):
    """Divide exact rank sums once, as the R package does

    `rank_mean` returns each score as one correctly rounded division of its integer rank sum by count x (K - 1)

    This function takes the integer sums of (min rank - 1), the valid entries counted and K - 1, and returns sum / (count x (K - 1)):
    both operands are exact while count x K < 2^53, so the score is the same on every computer and equal to R's (src/grid_sums.h,
    rank_mean). No valid entry gives NaN.

    Args:
        rank_sum: An int64 array of rank sums
        count: An int64 array of valid entries
        denom: A float64, the grid's valid entries minus 1
    Returns:
        A float64 array of scores
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return rank_sum.astype(np.float64) / (count.astype(np.float64) * denom)


@numba.njit(cache=True, error_model="numpy")
def grid_key(blocks, off, s, ii, jj, ai, bj, net):
    """The key of entry (ii, jj) of a block (Q, or F for the network grid), 0 for a skipped entry (the diagonal, 0, NaN)"""
    if ii == jj:
        return U64(0)
    f = blocks[off + ii * s + jj]
    v = f if net else (ai * bj) / f
    if v == 0 or np.isnan(v):
        return U64(0)
    return sortable_key(buckets.f64_bits(v))


@numba.njit(cache=True, error_model="numpy")
def sample_key(blocks, offsets, sizes, starts, a, b, net, step, sfirst, k):
    blk = np.searchsorted(sfirst, k, side="right") - 1
    s = sizes[blk]
    q = (k - sfirst[blk]) * step
    jj = q // s
    ii = q - jj * s
    st = starts[blk]
    return grid_key(blocks, offsets[blk], s, ii, jj, a[st + ii], b[st + jj], net)


@numba.njit(cache=True, error_model="numpy")
def count_rows(blocks, offsets, sizes, starts, row_sample, a, b, net, r0, r1, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, cnt):
    for cell in range(r0, r1):
        blk = row_sample[cell]
        s = sizes[blk]
        st = starts[blk]
        ii = cell - st
        ai = a[cell]
        for jj in range(s):
            key = grid_key(blocks, offsets[blk], s, ii, jj, ai, b[st + jj], net)
            if key != U64(0):
                cnt[locate(key, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)] += 1


@numba.njit(cache=True, error_model="numpy")
def place_pairs(blocks, offsets, sizes, starts, row_sample, a, b, net, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, pos, pool,
                idx, row_cnt, col_cnt):
    """Place each valid entry's key and its (row, column) cells by bucket, counting each row's and column's valid entries"""
    for cell in range(len(row_sample)):
        blk = row_sample[cell]
        s = sizes[blk]
        st = starts[blk]
        ii = cell - st
        ai = a[cell]
        rc = 0
        for jj in range(s):
            key = grid_key(blocks, offsets[blk], s, ii, jj, ai, b[st + jj], net)
            if key != U64(0):
                d = locate(key, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)
                pool[pos[d]] = key
                idx[pos[d]] = (np.int64(cell) << 32) | (st + jj)
                pos[d] += 1
                rc += 1
                col_cnt[st + jj] += 1
        row_cnt[cell] = rc


@numba.njit(cache=True, error_model="numpy")
def sort_pairs(pool, idx, start, d0, d1):
    """Sort each bucket's keys, their cells alongside: insertion sort up to SMALL_BUCKET keys, else by argsort"""
    for d in range(d0, d1):
        a = start[d]
        b = start[d + 1]
        if b - a > SMALL_BUCKET:
            o = np.argsort(pool[a:b], kind="mergesort")
            pool[a:b] = pool[a:b][o]
            idx[a:b] = idx[a:b][o]
            continue
        for i in range(a + 1, b):
            v = pool[i]
            w = idx[i]
            j = i - 1
            while j >= a and pool[j] > v:
                pool[j + 1] = pool[j]
                idx[j + 1] = idx[j]
                j -= 1
            pool[j + 1] = v
            idx[j + 1] = w


@numba.njit(cache=True, error_model="numpy")
def sum_pairs(pool, idx, K, row_sum, col_sum):
    """Walk the sorted keys: an entry's min rank - 1 is the position of the first key equal to its own"""
    r = 0
    for i in range(K):
        if i == 0 or pool[i] != pool[i - 1]:
            r = i
        row_sum[idx[i] >> 32] += r
        col_sum[idx[i] & 0xFFFFFFFF] += r


@numba.njit(cache=True, error_model="numpy")
def rank_one(blocks, offsets, sizes, starts, row_sample, a, b, net, step, sfirst, skeys, cell_base, cell_shift, cnt, start, pool, idx,
             row_sum, row_cnt, col_sum, col_cnt):
    """Rank one grid on one thread: integer rank sums and counts of every row and column; returns K"""
    n = len(row_sample)
    ns = sfirst[-1]
    for k in range(ns):
        skeys[k] = sample_key(blocks, offsets, sizes, starts, a, b, net, step, sfirst, k)
    lo, cshift, mask, ncoarse, nb = make_buckets(skeys, ns, cell_base, cell_shift)
    cnt[:nb + 2] = 0
    count_rows(blocks, offsets, sizes, starts, row_sample, a, b, net, 0, n, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, cnt)
    start[0] = 0
    for d in range(nb + 2):
        start[d + 1] = start[d] + cnt[d]
        cnt[d] = start[d]
    col_cnt[:] = 0
    place_pairs(blocks, offsets, sizes, starts, row_sample, a, b, net, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, cnt, pool, idx,
                row_cnt, col_cnt)
    sort_pairs(pool, idx, start, 0, nb + 2)
    K = start[nb + 2]
    row_sum[:] = 0
    col_sum[:] = 0
    sum_pairs(pool, idx, K, row_sum, col_sum)

    return K


@numba.njit(parallel=True, cache=True, error_model="numpy")
def rank_small(blocks, offsets, sizes, starts, row_sample, A, B, lig, rec, step, cnt, start, skeys, cell_base, cell_shift, pool, idx, av, bv,
               row_sum, row_cnt, col_sum, col_cnt, K):
    """Grids side by side, one per thread, each thread with its own buffers (one row of each, by thread id)"""
    n = len(row_sample)
    sfirst = sample_count(sizes, step)
    for g in numba.prange(len(lig)):
        t = numba.get_thread_id()
        net = lig[g] < 0
        for c in range(n):
            av[t, c] = 1.0 if net else A[c, lig[g]]
            bv[t, c] = 1.0 if net else B[rec[g], c]
        K[g] = rank_one(blocks, offsets, sizes, starts, row_sample, av[t], bv[t], net, step, sfirst, skeys[t], cell_base[t], cell_shift[t],
                        cnt[t], start[t], pool[t], idx[t], row_sum[g], row_cnt[g], col_sum[g], col_cnt[g])


def side_by_side(threads, grid_bytes):
    """Threads for grids scored side by side: as many as keep their buffers within SIDE_BY_SIDE bytes, at least 4 (more grids at
    once than the caches hold only add memory traffic: 500k-entry grids took 431 ms on 8 threads and 481 ms on 16)"""
    return int(min(threads, max(4, SIDE_BY_SIDE // max(grid_bytes, 1))))


def workspace(layout, name, shape, dtype):
    """A buffer kept on the layout from one kernel call to the next (new memory is slow to first touch)"""
    if layout.work is None:
        layout.work = {}
    buf = layout.work.get(name)
    if buf is None or buf.shape != shape or buf.dtype != dtype:
        layout.work.pop(name, None)
        buf = np.empty(shape, dtype=dtype)
        layout.work[name] = buf
    return buf


def rank_grids(layout, A, B, lig, rec, threads):
    """Integer rank sums and counts (grid x cell arrays in layout order: row sums, row counts, column sums, column counts) and K"""
    G = len(lig)
    sums = [np.zeros((G, layout.n), dtype=np.int64) for _ in range(4)]
    K = np.zeros(G, dtype=np.int64)
    if G > 0:
        numba.set_num_threads(threads)
        small = threads == 1 or 16 * layout.total * threads <= BUDGET
        if not small:
            kernel_big.rank_grids_big(layout, A, B, lig, rec, threads, sums, K)
            return sums, K
        args = (layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, layout.total, np.ascontiguousarray(A),
                np.ascontiguousarray(B), np.asarray(lig, dtype=np.int64), np.asarray(rec, dtype=np.int64), sample_step(layout.total))
        threads = side_by_side(threads, 16 * layout.total)
        numba.set_num_threads(threads)
        step = args[-1]
        ns = int(sample_count(layout.sizes, step)[-1])
        bufs = [workspace(layout, "cnt", (threads, IDS_MAX + 2), np.int64), workspace(layout, "start", (threads, IDS_MAX + 3), np.int64),
                workspace(layout, "skeys", (threads, ns + 1), np.uint64),
                workspace(layout, "cell_base", (threads, 1 << COARSE_BITS), np.uint64),
                workspace(layout, "cell_shift", (threads, 1 << COARSE_BITS), np.uint64),
                workspace(layout, "pool", (threads, layout.total), np.uint64), workspace(layout, "idx", (threads, layout.total), np.int64),
                workspace(layout, "av", (threads, layout.n), np.float64), workspace(layout, "bv", (threads, layout.n), np.float64)]
        rank_small(*args[:5], *args[6:], *bufs, *sums, K)

    return sums, K


def score_grids_cpu(layout, A, B, lig, rec, threads):
    """Score many grids on the CPU

    `score_grids_cpu` returns the sender and receiver scores of a list of grids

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
    (row_sum, row_cnt, col_sum, col_cnt), K = rank_grids(layout, A, B, lig, rec, threads)
    denom = (K - 1).astype(np.float64)[:, None]

    return rank_mean(row_sum, row_cnt, denom).T.copy(), rank_mean(col_sum, col_cnt, denom).T.copy()
