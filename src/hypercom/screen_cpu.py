"""Grid screening on the CPU: bounds of the sender and receiver scores of cell x cell grids without ranking them

The R package's src/screen_grids.cpp in numba, bucket table and all, so the bounds are R's to the bit. Each entry Q = (a b) / F of
a within-sample block (the kernel's expression and skipped entries) is placed in a value bucket of its order-preserving key. With
S_d the entries in the buckets below bucket d, an entry of bucket d has min rank - 1 in [S_d, S_{d+1} - 1], so integer sums of these
bounds over a cell's row (sender) or column (receiver), divided as the kernel divides, bound its score.

Buckets: buckets.make_buckets, from a sample of the entries.
Two passes per grid: the first counts the entries of each bucket and keeps each entry's bucket id (2 B), the second adds the bounds.

Small grids run one per thread (each thread its own buffers: 2 B per entry for the ids); grids whose ids for every thread would
pass ID_BUDGET run one at a time on all threads, in chunks of about equal entries taken dynamically (kernel_big.make_chunks), counts
and column sums per thread and merged (integers: the bounds do not depend on the threads). Memory mode screens the keys of f2 the
same way (screen_chunked with the keys of Λ's tiles).
"""
import numba
import numpy as np

from hypercom import kernel_big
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
def sample_keys(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, step, parts, skeys):
    """The bucket sample: every step-th entry of each block counted column-major from its first (R's sample, so R's bucket table)"""
    sfirst = sample_count(sizes, step)
    ns = sfirst[-1]
    for p in numba.prange(parts):
        for k in range(ns * p // parts, ns * (p + 1) // parts):
            blk = np.searchsorted(sfirst, k, side="right") - 1
            s = sizes[blk]
            q = (k - sfirst[blk]) * step
            jj = q // s
            ii = q - jj * s
            skeys[k] = kernel_big.entry_key(mode, blocks, lam, offsets[blk], toff[blk], s, starts[blk], ii * s + jj, a, b, net, c1, c2, sgn)


@numba.njit(parallel=True, cache=True, error_model="numpy")
def count_chunks(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, cb0, cb1, ci0, ci1, lo, cshift, mask, ncoarse,
                 cell_base, cell_shift, nb, ids, cnt, kbuf):
    """Each entry's bucket id (SKIP if skipped) and each thread's entries per bucket (cnt zeroed by the caller)"""
    for ch in numba.prange(len(cb0)):
        t = numba.get_thread_id()
        kb = kbuf[t]
        c = cnt[t]
        for blk in range(cb0[ch], cb1[ch]):
            s = sizes[blk]
            st = starts[blk]
            off = offsets[blk]
            for ii in range(ci0[ch], min(ci1[ch], s)):
                kernel_big.fill_keys(mode, blocks, lam, off, toff[blk], s, st, ii, a, b, net, c1, c2, sgn, kb)
                row = off + ii * s
                for jj in range(s):
                    k = kb[jj]
                    if k == U64(0):
                        ids[row + jj] = SKIP
                        continue
                    d = locate(k, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)
                    ids[row + jj] = d
                    c[d] += 1


@numba.njit(parallel=True, cache=True, error_model="numpy")
def bucket_starts(cnt, nchunks, NB, start):
    step = 256
    for u in numba.prange((NB + step - 1) // step):
        for d in range(u * step, min(NB, (u + 1) * step)):
            x = np.int64(0)
            for ch in range(nchunks):
                x += cnt[ch, d]
            start[d + 1] = x
    start[0] = 0
    for d in range(NB):
        start[d + 1] += start[d]


@numba.njit(parallel=True, cache=True, error_model="numpy")
def sum_chunks(offsets, sizes, starts, cb0, cb1, ci0, ci1, ids, start, row_lo, row_hi, row_cnt, acc):
    """The bound sums of each row (a chunk's rows are its own) and each thread's column sums (lo, hi, skipped at 3 j, 3 j + 1, 3 j + 2)"""
    for ch in numba.prange(len(cb0)):
        col3 = acc[numba.get_thread_id()]
        for blk in range(cb0[ch], cb1[ch]):
            s = sizes[blk]
            st = starts[blk]
            off = offsets[blk]
            for ii in range(ci0[ch], min(ci1[ch], s)):
                base = off + ii * s
                rl = np.int64(0)
                rh = np.int64(0)
                rc = np.int64(0)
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
                row_lo[st + ii] = rl
                row_hi[st + ii] = rh
                row_cnt[st + ii] = rc


@numba.njit(parallel=True, cache=True, error_model="numpy")
def write_all(row_lo, row_hi, row_cnt, col3, sizes, row_sample, denom, slo, shi, rlo, rhi, parts):
    n = len(row_sample)
    for p in numba.prange(parts):
        write_bounds(row_lo, row_hi, row_cnt, col3, sizes, row_sample, denom, slo, shi, rlo, rhi, n * p // parts, n * (p + 1) // parts)


class ScreenWork:
    """Buffers of chunked screening kept from one call to the next"""

    def __init__(self, layout, threads):
        self.threads = threads
        self.chunks = kernel_big.make_chunks(layout.sizes, threads * kernel_big.CHUNKS_PER_THREAD)
        mb = int(layout.sizes.max())
        self.ids = np.empty(layout.total, dtype=np.uint16)
        self.cnt = np.empty((threads, IDS_MAX + 2), dtype=np.uint32)
        self.start = np.empty(IDS_MAX + 3, dtype=np.int64)
        self.kbuf = np.empty((threads, mb), dtype=np.uint64)
        self.acc = np.empty((threads, 3 * layout.n), dtype=np.int64)
        self.cell_base = np.empty(1 << COARSE_BITS, dtype=np.uint64)
        self.cell_shift = np.empty(1 << COARSE_BITS, dtype=np.uint64)
        self.skeys = np.empty(int(sample_count(layout.sizes, sample_step(layout.total))[-1]) + 1, dtype=np.uint64)


def screen_chunked(layout, sources, G, threads):
    """Screen G grids one at a time on all threads, in chunks of about equal entries taken dynamically; sources(g) gives grid g's
    kernel_big.KeySource. Returns the four bound arrays (grid x cell, layout order)"""
    numba.set_num_threads(threads)
    if layout.work is None:
        layout.work = {}
    w = layout.work.get("screen")
    if w is None or w.threads != threads:
        layout.work.pop("screen", None)
        w = ScreenWork(layout, threads)
        layout.work["screen"] = w
    n = layout.n
    out = [np.empty((G, n)) for _ in range(4)]
    step = sample_step(layout.total)
    ns = len(w.skeys) - 1
    cb0, cb1, ci0, ci1, whole = w.chunks
    row_lo = np.empty(n, dtype=np.int64)
    row_hi = np.empty(n, dtype=np.int64)
    row_cnt = np.empty(n, dtype=np.int64)
    old = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(1)
    try:
        for g in range(G):
            sa = sources(g).args(layout)
            sample_keys(*sa, step, threads, w.skeys)
            lo, cshift, mask, ncoarse, nb = make_buckets(w.skeys, ns, w.cell_base, w.cell_shift)
            lo, mask = np.uint64(lo), np.uint64(mask)  # back from numba as Python ints: below 2^63 they would be typed int64
            w.cnt[:, :nb + 2] = 0
            count_chunks(*sa, cb0, cb1, ci0, ci1, lo, cshift, mask, ncoarse, w.cell_base, w.cell_shift, nb, w.ids, w.cnt, w.kbuf)
            bucket_starts(w.cnt, threads, nb + 2, w.start)
            denom = np.float64(w.start[nb + 2]) - 1.0
            w.acc[:] = 0
            sum_chunks(layout.offsets, layout.sizes, layout.starts, cb0, cb1, ci0, ci1, w.ids, w.start, row_lo, row_hi, row_cnt, w.acc)
            col3 = w.acc.sum(axis=0)
            write_all(row_lo, row_hi, row_cnt, col3, layout.sizes, layout.row_sample, denom, out[0][g], out[1][g], out[2][g], out[3][g],
                      threads)
    finally:
        numba.set_parallel_chunksize(old)

    return out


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
            At = np.ascontiguousarray(A.T)
            Bc = np.ascontiguousarray(B)
            out = screen_chunked(layout, lambda g: kernel_big.KeySource(layout, At[lig[g]], Bc[rec[g]]), G, threads)

    return {k: np.ascontiguousarray(v.T) for k, v in zip(["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"], out)}
