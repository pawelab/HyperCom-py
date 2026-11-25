"""Grid screening on the CPU: bounds of the sender and receiver scores of cell x cell grids without ranking them

The R package's src/screen_grids.cpp in numba, bucket table and all, so the bounds are R's to the bit. Each entry Q = (a b) / F of
a within-sample block (the kernel's expression and skipped entries) is placed in a value bucket of its order-preserving key. With
S_d the entries in the buckets below bucket d, an entry of bucket d has min rank - 1 in [S_d, S_{d+1} - 1], so integer sums of these
bounds over a cell's row (sender) or column (receiver), divided as the kernel divides, bound its score.

Buckets: buckets.make_buckets, from a sample of the entries.
Two passes per grid: the first counts the entries of each bucket and keeps each entry's bucket id (2 B), the second adds the bounds.

All grids of a call run in one numba call. Small grids run one per thread (each thread its own buffers: 2 B per entry for the ids);
grids whose ids for every thread would pass ID_BUDGET run one at a time on all threads, rows split among them, counts and column
sums per thread and merged (integers: the bounds do not depend on the threads). Memory mode screens the keys of f2 the same way.
"""
import numba
import numpy as np

from hypercom import kernel_cpu
from hypercom.buckets import COARSE_BITS, IDS_MAX, SKIP, U64, entry_key, locate, make_buckets, sample_count, sample_one, sample_step

ID_BUDGET = 1 << 27


@numba.njit(cache=True, error_model="numpy")
def count_rows(blocks, offsets, sizes, starts, row_sample, a, b, r0, r1, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, ids, cnt):
    for cell in range(r0, r1):
        blk = row_sample[cell]
        s = sizes[blk]
        st = starts[blk]
        ii = cell - st
        off = offsets[blk]
        base = off + ii * s
        ai = a[cell]
        for jj in range(s):
            key = entry_key(blocks, off, s, ii, jj, ai, b[st + jj])
            if key == U64(0):
                ids[base + jj] = SKIP
                continue
            d = locate(key, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)
            cnt[d] += 1
            ids[base + jj] = d


@numba.njit(cache=True, error_model="numpy")
def sum_rows(offsets, sizes, starts, row_sample, ids, start, r0, r1, row_lo, row_hi, row_cnt, col3):
    for cell in range(r0, r1):
        blk = row_sample[cell]
        s = sizes[blk]
        st = starts[blk]
        base = offsets[blk] + (cell - st) * s
        rl = 0
        rh = 0
        rc = 0
        for jj in range(s):
            d = ids[base + jj]
            c = 3 * (st + jj)
            if d == SKIP:
                col3[c + 2] += 1
                continue
            lo = start[d]
            hi = start[d + 1]
            rl += lo
            rh += hi
            rc += 1
            col3[c] += lo
            col3[c + 1] += hi
        row_lo[cell] = rl
        row_hi[cell] = rh
        row_cnt[cell] = rc


@numba.njit(cache=True, error_model="numpy")
def write_bounds(row_lo, row_hi, row_cnt, col3, sizes, row_sample, denom, slo, shi, rlo, rhi, c0, c1):
    """Divide the integer bound sums as the kernel divides: lo = sum / (count (K - 1)), hi = (sum - count) / (count (K - 1))"""
    for cell in range(c0, c1):
        rc = row_cnt[cell]
        d = np.float64(rc) * denom
        slo[cell] = np.float64(row_lo[cell]) / d
        shi[cell] = np.float64(row_hi[cell] - rc) / d
        cc = sizes[row_sample[cell]] - col3[3 * cell + 2]
        d = np.float64(cc) * denom
        rlo[cell] = np.float64(col3[3 * cell]) / d
        rhi[cell] = np.float64(col3[3 * cell + 1] - cc) / d


@numba.njit(cache=True, error_model="numpy")
def screen_one(blocks, offsets, sizes, starts, row_sample, a, b, step, sfirst, skeys, cell_base, cell_shift, ids, cnt, start, row_lo,
               row_hi, row_cnt, col3, slo, shi, rlo, rhi):
    """Screen one grid on one thread"""
    n = len(row_sample)
    ns = sfirst[-1]
    for k in range(ns):
        skeys[k] = sample_one(blocks, offsets, sizes, starts, a, b, step, sfirst, k)
    lo, cshift, mask, ncoarse, nb = make_buckets(skeys, ns, cell_base, cell_shift)
    cnt[:nb + 2] = 0
    count_rows(blocks, offsets, sizes, starts, row_sample, a, b, 0, n, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb, ids, cnt)
    start[0] = 0
    for d in range(nb + 2):
        start[d + 1] = start[d] + cnt[d]
    denom = np.float64(start[nb + 2]) - 1.0
    col3[:3 * n] = 0
    sum_rows(offsets, sizes, starts, row_sample, ids, start, 0, n, row_lo, row_hi, row_cnt, col3)
    write_bounds(row_lo, row_hi, row_cnt, col3, sizes, row_sample, denom, slo, shi, rlo, rhi, 0, n)


@numba.njit(parallel=True, cache=True, error_model="numpy")
def screen_small(blocks, offsets, sizes, starts, row_sample, A, B, lig, rec, step, ids, cnt, start, skeys, cell_base, cell_shift, rows, col3,
                 av, bv, slo, shi, rlo, rhi):
    """Grids side by side, one per thread, each thread with its own buffers (one row of each, by thread id)"""
    n = len(row_sample)
    sfirst = sample_count(sizes, step)
    for g in numba.prange(len(lig)):
        t = numba.get_thread_id()
        for c in range(n):
            av[t, c] = A[c, lig[g]]
            bv[t, c] = B[rec[g], c]
        screen_one(blocks, offsets, sizes, starts, row_sample, av[t], bv[t], step, sfirst, skeys[t], cell_base[t], cell_shift[t], ids[t],
                   cnt[t], start[t], rows[t, 0], rows[t, 1], rows[t, 2], col3[t], slo[g], shi[g], rlo[g], rhi[g])


@numba.njit(parallel=True, cache=True, error_model="numpy")
def screen_big(blocks, offsets, sizes, starts, row_sample, total, A, B, lig, rec, step, nchunks, slo, shi, rlo, rhi):
    """Grids one at a time, rows split among all threads"""
    n = len(row_sample)
    sfirst = sample_count(sizes, step)
    ns = sfirst[-1]
    ids = np.empty(total, dtype=np.uint16)
    cnt = np.empty((nchunks, IDS_MAX + 2), dtype=np.int64)
    start = np.empty(IDS_MAX + 3, dtype=np.int64)
    skeys = np.empty(ns + 1, dtype=np.uint64)
    cell_base = np.empty(1 << COARSE_BITS, dtype=np.uint64)
    cell_shift = np.empty(1 << COARSE_BITS, dtype=np.uint64)
    row_lo = np.empty(n, dtype=np.int64)
    row_hi = np.empty(n, dtype=np.int64)
    row_cnt = np.empty(n, dtype=np.int64)
    col3 = np.empty((nchunks, 3 * n), dtype=np.int64)
    col_sum = np.empty(3 * n, dtype=np.int64)
    a = np.empty(n)
    b = np.empty(n)
    for g in range(len(lig)):
        for c in range(n):
            a[c] = A[c, lig[g]]
            b[c] = B[rec[g], c]
        for ch in numba.prange(nchunks):
            for k in range(ns * ch // nchunks, ns * (ch + 1) // nchunks):
                skeys[k] = sample_one(blocks, offsets, sizes, starts, a, b, step, sfirst, k)
        lo, cshift, mask, ncoarse, nb = make_buckets(skeys, ns, cell_base, cell_shift)
        for ch in numba.prange(nchunks):
            cnt[ch, :nb + 2] = 0
            count_rows(blocks, offsets, sizes, starts, row_sample, a, b, n * ch // nchunks, n * (ch + 1) // nchunks, lo, cshift, mask,
                       ncoarse, cell_base, cell_shift, nb, ids, cnt[ch])
        for ch in numba.prange(nchunks):
            for d in range((nb + 2) * ch // nchunks, (nb + 2) * (ch + 1) // nchunks):
                x = 0
                for t in range(nchunks):
                    x += cnt[t, d]
                start[d + 1] = x
        start[0] = 0
        for d in range(nb + 2):
            start[d + 1] += start[d]
        denom = np.float64(start[nb + 2]) - 1.0
        for ch in numba.prange(nchunks):
            col3[ch, :] = 0
            sum_rows(offsets, sizes, starts, row_sample, ids, start, n * ch // nchunks, n * (ch + 1) // nchunks, row_lo, row_hi, row_cnt,
                     col3[ch])
        for ch in numba.prange(nchunks):
            for c in range(3 * n * ch // nchunks, 3 * n * (ch + 1) // nchunks):
                x = 0
                for t in range(nchunks):
                    x += col3[t, c]
                col_sum[c] = x
        for ch in numba.prange(nchunks):
            write_bounds(row_lo, row_hi, row_cnt, col_sum, sizes, row_sample, denom, slo[g], shi[g], rlo[g], rhi[g], n * ch // nchunks,
                         n * (ch + 1) // nchunks)


def screen_blocks(layout, A, B, lig, rec, threads):
    """Bound the sender and receiver scores of many grids (exact blocks); four cell x grid arrays in layout order"""
    G = len(lig)
    out = [np.empty((G, layout.n)) for _ in range(4)]
    if G > 0:
        numba.set_num_threads(threads)
        step = sample_step(layout.total)
        args = (layout.blocks, layout.offsets, layout.sizes, layout.starts, layout.row_sample, layout.total, np.ascontiguousarray(A),
                np.ascontiguousarray(B), lig.astype(np.int64), rec.astype(np.int64), step)
        if threads == 1 or 2 * layout.total * threads <= ID_BUDGET:
            threads = kernel_cpu.side_by_side(threads, 16 * layout.total)
            numba.set_num_threads(threads)
            ws = kernel_cpu.workspace
            ns = int(sample_count(layout.sizes, step)[-1])
            bufs = [ws(layout, "ids", (threads, layout.total), np.uint16), ws(layout, "cnt", (threads, IDS_MAX + 2), np.int64),
                    ws(layout, "start", (threads, IDS_MAX + 3), np.int64), ws(layout, "skeys", (threads, ns + 1), np.uint64),
                    ws(layout, "cell_base", (threads, 1 << COARSE_BITS), np.uint64),
                    ws(layout, "cell_shift", (threads, 1 << COARSE_BITS), np.uint64), ws(layout, "rows", (threads, 3, layout.n), np.int64),
                    ws(layout, "col3", (threads, 3 * layout.n), np.int64), ws(layout, "av", (threads, layout.n), np.float64),
                    ws(layout, "bv", (threads, layout.n), np.float64)]
            screen_small(*args[:5], *args[6:], *bufs, *out)
        else:
            screen_big(*args, threads, *out)

    return {k: np.ascontiguousarray(v.T) for k, v in zip(["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"], out)}
