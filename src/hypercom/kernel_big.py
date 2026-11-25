"""Grid kernel for big grids on all threads, as the R package's team kernel (src/grid_team.h, grid_buckets.h, grid_place.h,
grid_sort.h, grid_sums.h)

One grid at a time, its stages split among the threads, each a parallel loop over work units taken dynamically:
1. Sample: every step-th entry of each block (about 2^22 keys) gives the key range, cut into at most 2^18 cells, and each cell's
   sampled count; the cells are grouped into equal-count buckets (about cap / 65536 of them, 2,048 to 8,192), each at most 48 key
   bits wide. Keys outside the sampled range go to two catch-alls, 0 and nb + 1.
2. Count: the blocks are cut into chunks of about equal entries (whole blocks, or row ranges of a big block). Each entry's bucket
   is stored (2 B, SKIP for the diagonal, 0 and NaN) and each chunk counts its entries per bucket.
3. Split: the counts become each chunk's offset in each bucket, so a bucket is one run with no slack.
4. Place: each entry's key bits relative to its bucket go to its bucket's run in position order, 6 B (8 B in the catch-alls and any
   bucket wider than 48 bits), through 64-byte staging lines written with non-temporal stores.
5. Rank: each bucket is sorted in cache as packed (key bits << I | index) words, cut by its top bits into sub-buckets and pieces of
   ~2^10, and each entry's min rank within the bucket goes over its slot (4 B).
6. Sum: the entries are walked in position order again; the stored bucket and a cursor per bucket give each entry's rank. Row sums
   and counts are exact integers per row, column sums per thread, added at the end.

Memory per within-sample entry: the F block (8 B), the bucket id (2 B), the key slot (6 B): 16 B, as R. Any partition of the keys in
order gives the same ranks, so the integer sums, and the scores, do not depend on the buckets, chunks or threads.

Memory mode (f2) ranks the integer keys made from Λ's tiles the same way, in `passes` ranges of buckets one after the other, each
entry's bucket recomputed at each pass instead of stored (grid_passes.h): about 3 B of tiles plus 6 / passes B of key slots per entry.
"""
import os
import time

import numba
import numpy as np

from hypercom.buckets import SKIP, U64, bit_width, f64_bits
from hypercom.memops import address, load_u16, load_u32, load_u64, store_fence, store_u16, store_u32, store_u64, stream_line

SAMPLE_STEP = 61
SAMPLE_FIRST = 3
RANK_SAMPLE_BITS = 22
TABLE_BITS = 18
BUCKET_TARGET = 65536
BUCKETS_MIN = 2048
BUCKETS_MAX = 8192
IDS_MAX = 65533
NARROW_BITS = 48
B1_LIMIT = 15
B1_MIN = 11
B1_MAX = 14
FILL_BITS = 8
TOP_BITS = 16
PIECE_BITS = 10
SUB_BITS = 8
INSERTION_MAX = 32
RANK_UNITS = 16
PASS_SLACK_DIV = 8
PASS_SLACK_MAX = 1 << 26
TILE_BYTES = 6 * 8 * 8
SIGN = U64(1 << 63)
CHUNKS_PER_THREAD = 16
CHUNK_MAX = 1 << 31
BUF_ENTRIES = 1 << 17
MASK48 = U64((1 << 48) - 1)
MASK32 = U64(0xFFFFFFFF)
NAN_BITS2 = U64(0x7FF0000000000000 << 1 & 0xFFFFFFFFFFFFFFFF)
PHASES = os.environ.get("HYPERCOM_PHASES", "") not in ("", "0")


def make_chunks(sizes, parts):
    """Chunks of about total / parts entries: runs of whole blocks, or row ranges of a block bigger than that (grid_team.h Team)

    Returns int64 arrays b0, b1, i0, i1 (blocks [b0, b1), rows [i0, min(i1, s)) of each) and whole (1: the chunk's column sums are
    complete in it)
    """
    total = int((sizes.astype(np.int64) ** 2).sum())
    target = min(max(1, -(-total // parts)), CHUNK_MAX)
    out = []
    open_blk = 0
    filled = 0
    for blk, s in enumerate(sizes.tolist()):
        if s * s > target:
            if filled:
                out.append((open_blk, blk, 0, 1 << 62, 1))
            k = min(s, -(-(s * s) // target))
            for q in range(k):
                out.append((blk, blk + 1, s * q // k, s * (q + 1) // k, 1 if k == 1 else 0))
            open_blk = blk + 1
            filled = 0
        else:
            filled += s * s
            if filled >= target:
                out.append((open_blk, blk + 1, 0, 1 << 62, 1))
                open_blk = blk + 1
                filled = 0
    if filled:
        out.append((open_blk, len(sizes), 0, 1 << 62, 1))
    arr = np.array(out, dtype=np.int64).reshape(-1, 5)

    return arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy(), arr[:, 3].copy(), arr[:, 4].copy()


@numba.njit(cache=True, error_model="numpy", inline="always")
def skipped_bits(u):
    """A zero or NaN by its bits (R's zero_or_nan)"""
    u2 = u << U64(1)
    return u2 == U64(0) or u2 > NAN_BITS2


@numba.njit(cache=True, error_model="numpy", inline="always")
def flip_key(u):
    """The order-preserving key of a double's bits: ~u if negative, else u with the sign bit set (never 0 for a number)"""
    return u ^ ((U64(0) - (u >> U64(63))) | SIGN)


@numba.njit(cache=True, error_model="numpy", inline="always")
def lam_value(lam, t0, ii, jj):
    """Λ - base of entry (ii, jj) of the block whose tiles start at t0 (f2.tile_value, as one 8-byte load)"""
    I = ii >> 3
    J = jj >> 3
    if I <= J:
        o = t0 + TILE_BYTES * (J * (J + 1) // 2 + I) + 6 * (8 * (jj & 7) + (ii & 7))
    else:
        o = t0 + TILE_BYTES * (I * (I + 1) // 2 + J) + 6 * (8 * (ii & 7) + (jj & 7))
    return np.int64(load_u64(lam, o) & MASK48)


@numba.njit(cache=True, error_model="numpy", inline="always")
def entry_key(mode, blocks, lam, off, t0, s, st, p, a, b, net, c1, c2, sgn):
    """The key of entry p (row-major) of a block, 0 if skipped: from Q = (a b) / F (mode 0) or from Λ's tiles (mode 1, f2.lam_key)"""
    ii = p // s
    jj = p - ii * s
    if ii == jj:
        return U64(0)
    if mode == 1:
        return U64(c1[st + ii] + c2[st + jj] + sgn * lam_value(lam, t0, ii, jj)) ^ SIGN
    f = blocks[off + p]
    u = f64_bits(f if net else (a[st + ii] * b[st + jj]) / f)
    if skipped_bits(u):
        return U64(0)
    return flip_key(u)


@numba.njit(cache=True, error_model="numpy")
def fill_keys(mode, blocks, lam, off, t0, s, st, ii, a, b, net, c1, c2, sgn, kb):
    """The keys of row ii of a block into kb, 0 for the skipped (the diagonal; zeros and NaN of Q)"""
    if mode == 1:
        I = ii >> 3
        i7 = ii & 7
        ci = c1[st + ii]
        for J in range((s + 7) >> 3):
            j0 = J << 3
            j1 = min(j0 + 8, s)
            if I <= J:
                tb = t0 + TILE_BYTES * (J * (J + 1) // 2 + I) + 6 * i7
                for jj in range(j0, j1):
                    v = np.int64(load_u64(lam, tb + 48 * (jj & 7)) & MASK48)
                    kb[jj] = U64(ci + c2[st + jj] + sgn * v) ^ SIGN
            else:
                tb = t0 + TILE_BYTES * (I * (I + 1) // 2 + J) + 48 * i7
                for jj in range(j0, j1):
                    v = np.int64(load_u64(lam, tb + 6 * (jj & 7)) & MASK48)
                    kb[jj] = U64(ci + c2[st + jj] + sgn * v) ^ SIGN
    else:
        row = off + ii * s
        if net:
            for jj in range(s):
                u = f64_bits(blocks[row + jj])
                kb[jj] = U64(0) if skipped_bits(u) else flip_key(u)
        else:
            ai = a[st + ii]
            for jj in range(s):
                u = f64_bits((ai * b[st + jj]) / blocks[row + jj])
                kb[jj] = U64(0) if skipped_bits(u) else flip_key(u)
    kb[ii] = U64(0)


@numba.njit(parallel=True, cache=True, error_model="numpy")
def sample_range(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, step, parts, lo, hi):
    """Each part's min and max key of its share of the sample (every step-th entry of each block from SAMPLE_FIRST)"""
    for me in numba.prange(parts):
        x = ~U64(0)
        y = U64(0)
        for blk in range(len(sizes)):
            s = sizes[blk]
            s2 = s * s
            ns = (s2 - SAMPLE_FIRST - 1) // step + 1 if s2 > SAMPLE_FIRST else 0
            for k in range(ns * me // parts, ns * (me + 1) // parts):
                key = entry_key(mode, blocks, lam, offsets[blk], toff[blk], s, starts[blk], SAMPLE_FIRST + k * step, a, b, net, c1, c2, sgn)
                if key != U64(0):
                    x = min(x, key)
                    y = max(y, key)
        lo[me] = x
        hi[me] = y


@numba.njit(parallel=True, cache=True, error_model="numpy")
def sample_cells(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, step, parts, lo, tc, hist):
    """Each part's sampled entries per cell of 2^tc keys from lo"""
    for me in numba.prange(parts):
        h = hist[me]
        h[:] = 0
        for blk in range(len(sizes)):
            s = sizes[blk]
            s2 = s * s
            ns = (s2 - SAMPLE_FIRST - 1) // step + 1 if s2 > SAMPLE_FIRST else 0
            for k in range(ns * me // parts, ns * (me + 1) // parts):
                key = entry_key(mode, blocks, lam, offsets[blk], toff[blk], s, starts[blk], SAMPLE_FIRST + k * step, a, b, net, c1, c2, sgn)
                if key != U64(0):
                    h[np.int64((key - lo) >> U64(tc))] += 1


@numba.njit(cache=True, error_model="numpy")
def count_buckets(hist, cap, tc, cmap, base, width):
    """Equal-count buckets from the cell counts (grid_buckets.h count_buckets): each cell's bucket in cmap, each bucket's first key
    (relative to lo) and key bits in base and width; returns nb, 0 if nothing was sampled"""
    ncell = hist.shape[1]
    total = np.int64(0)
    for k in range(ncell):
        x = np.int64(0)
        for me in range(hist.shape[0]):
            x += hist[me, k]
        hist[0, k] = x
        total += x
    if total == 0:
        return 0
    target = np.int64(min(BUCKETS_MAX, max(BUCKETS_MIN, cap // BUCKET_TARGET)))
    maxspan = np.int64(1) << min(TABLE_BITS, NARROW_BITS - tc)
    d = 0
    c0 = 0
    cum = np.int64(0)
    prev = np.int64(0)
    for k in range(ncell):
        share = cum * target // total
        if k == 0 or share != prev or k - c0 >= maxspan:
            if k > 0:
                width[d] = tc + bit_width(U64(k - c0 - 1))
            d += 1
            if d > IDS_MAX:
                return d
            c0 = k
            base[d] = U64(k) << U64(tc)
        cmap[k] = d
        prev = share
        cum += hist[0, k]
    width[d] = tc + bit_width(U64(ncell - c0 - 1))

    return d


@numba.njit(cache=True, error_model="numpy", inline="always")
def locate(key, lo, tc, ncell, nb, cmap):
    if key < lo:
        return 0
    h = (key - lo) >> U64(tc)
    if h >= U64(ncell):
        return nb + 1
    return np.int64(cmap[np.int64(h)])


@numba.njit(parallel=True, cache=True, error_model="numpy")
def count_chunks(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, cb0, cb1, ci0, ci1, lo, tc, ncell, nb, cmap,
                 store_ids, bc, cnt, kbuf):
    """Stage 2: each chunk's entries per bucket to cnt, and with store_ids each entry's bucket (SKIP if skipped) to bc"""
    for ch in numba.prange(len(cb0)):
        kb = kbuf[numba.get_thread_id()]
        c = cnt[ch]
        c[:nb + 2] = 0
        for blk in range(cb0[ch], cb1[ch]):
            s = sizes[blk]
            st = starts[blk]
            off = offsets[blk]
            for ii in range(ci0[ch], min(ci1[ch], s)):
                fill_keys(mode, blocks, lam, off, toff[blk], s, st, ii, a, b, net, c1, c2, sgn, kb)
                row = off + ii * s
                if store_ids:
                    for jj in range(s):
                        k = kb[jj]
                        if k == U64(0):
                            bc[row + jj] = SKIP
                            continue
                        d = locate(k, lo, tc, ncell, nb, cmap)
                        bc[row + jj] = d
                        c[d] += 1
                else:
                    for jj in range(s):
                        k = kb[jj]
                        if k != U64(0):
                            c[locate(k, lo, tc, ncell, nb, cmap)] += 1


@numba.njit(parallel=True, cache=True, error_model="numpy")
def split_buckets(cnt, nchunks, NB, tot):
    """Stage 3: each bucket's chunk counts to the chunks' offsets in the bucket; tot = bucket sizes"""
    step = 256
    for u in numba.prange((NB + step - 1) // step):
        for d in range(u * step, min(NB, (u + 1) * step)):
            x = np.int64(0)
            for ch in range(nchunks):
                e = cnt[ch, d]
                cnt[ch, d] = x
                x += e
            tot[d] = x


@numba.njit(cache=True, error_model="numpy")
def bucket_starts(tot, width, nb, start, wide):
    """Each bucket's first entry in key order, and whether its keys keep 8 bytes (the catch-alls, buckets wider than 48 bits)"""
    NB = nb + 2
    start[0] = 0
    for d in range(NB):
        start[d + 1] = start[d] + tot[d]
        wide[d] = 1 if d == 0 or d == nb + 1 or width[d] > NARROW_BITS else 0


@numba.njit(cache=True, error_model="numpy")
def storage(tot, wide, d0, d1, addr):
    """Where the keys of buckets [d0, d1) go in the pool: narrow buckets one after the other in 6-byte slots, each run starting at an
    even slot, then the wide ones in 8-byte slots. Returns the pool bytes needed"""
    narrow = np.int64(0)
    for d in range(d0, d1):
        if not wide[d]:
            addr[d] = 6 * narrow
            narrow += tot[d] + (tot[d] & 1)
    ext = (6 * narrow + 8 + 63) // 64 * 64
    for d in range(d0, d1):
        if wide[d]:
            addr[d] = ext
            ext += 8 * tot[d]

    return ext + 8


@numba.njit(cache=True, error_model="numpy", inline="always")
def compact_range(kb, s, kmin, kend, ix):
    """The columns of one row's keys in [kmin, kend] (not skipped) to ix, without a branch (each written, the count advanced by
    the in-range flag; grid_passes.h column_buckets_in); returns how many"""
    n = 0
    for jj in range(s):
        k = kb[jj]
        ix[n] = jj
        n += np.int64(k >= kmin) & np.int64(k <= kend) & np.int64(k != U64(0))
    return n


@numba.njit(cache=True, error_model="numpy", inline="always")
def put_key(pool, pa, stage, sa, cur, r0, wide, base, lo, d, k):
    """Key k of bucket d to its bucket's next slot (narrow buckets through their staging line)"""
    o = cur[d]
    if wide[d]:
        store_u64(pool, o, k)
        cur[d] = o + 8
        return
    low = k - lo - base[d]
    lpos = np.int64((pa + U64(o)) & U64(63))
    sb = sa + 64 * d
    if lpos + 6 <= 64:
        store_u32(stage, sb + lpos, low)
        store_u16(stage, sb + lpos + 4, low >> U64(32))
        if lpos + 6 == 64:
            flush_line(pool, o + 6 - 64, r0[d], stage, sb)
    else:
        for k6 in range(6):
            p = lpos + k6
            if p == 64:
                flush_line(pool, o - lpos, r0[d], stage, sb)
            stage[sb + (p & 63)] = np.uint8((low >> U64(8 * k6)) & U64(255))
    cur[d] = o + 6


@numba.njit(parallel=True, cache=True, error_model="numpy")
def place_chunks(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, cb0, cb1, ci0, ci1, lo, tc, ncell, nb, cmap,
                 base, use_ids, d0, d1, kmin, kend, bc, cnt, addr, wide, pool, kbuf, ixb, curb, r0b, stageb):
    """Stage 4: the key bits of each entry of buckets [d0, d1) to its place in its bucket's run, in position order (bucket from bc
    with use_ids, else recomputed for the row's keys in [kmin, kend], compacted first), narrow buckets through 64-byte staging lines: a line wholly inside this chunk's run of the
    bucket goes out with non-temporal stores, a line shared with a neighbouring run gets only this chunk's bytes (grid_place.h
    place_chunk_six_nt, grid_passes.h place_chunk_range)"""
    pa = address(pool)
    for ch in numba.prange(len(cb0)):
        t = numba.get_thread_id()
        kb = kbuf[t]
        ix = ixb[t]
        cur = curb[t]
        r0 = r0b[t]
        stage = stageb[t]
        sa = np.int64(address(stage) & U64(63))
        sa = 0 if sa == 0 else 64 - sa
        for d in range(d0, d1):
            cur[d] = addr[d] + (8 if wide[d] else 6) * np.int64(cnt[ch, d])
            r0[d] = cur[d]
        for blk in range(cb0[ch], cb1[ch]):
            s = sizes[blk]
            st = starts[blk]
            off = offsets[blk]
            for ii in range(ci0[ch], min(ci1[ch], s)):
                fill_keys(mode, blocks, lam, off, toff[blk], s, st, ii, a, b, net, c1, c2, sgn, kb)
                row = off + ii * s
                if use_ids:
                    for jj in range(s):
                        d = np.int64(bc[row + jj])
                        if d != SKIP:
                            put_key(pool, pa, stage, sa, cur, r0, wide, base, lo, d, kb[jj])
                else:
                    for q in range(compact_range(kb, s, kmin, kend, ix)):
                        k = kb[ix[q]]
                        put_key(pool, pa, stage, sa, cur, r0, wide, base, lo, locate(k, lo, tc, ncell, nb, cmap), k)
        for d in range(d0, d1):
            if wide[d]:
                continue
            o = cur[d]
            lpos = np.int64((pa + U64(o)) & U64(63))
            line = o - lpos
            frm = max(line, r0[d])
            for p in range(frm, o):
                pool[p] = stage[sa + 64 * d + (p - line)]
        store_fence()


@numba.njit(cache=True, error_model="numpy", inline="always")
def flush_line(pool, line, r0, stage, sb):
    if line >= r0:
        stream_line(pool, line, stage, sb)
    else:
        for p in range(r0, line + 64):
            pool[p] = stage[sb + (p - line)]


@numba.njit(cache=True, error_model="numpy")
def insertion_sort_sentinel(x, a, m, e0):
    """Sort x[a:a+m]: its minimum (in x[a:a+e0]) moved first, then insertion sort with no bounds test"""
    k = a
    for i in range(a + 1, a + e0):
        if x[i] < x[k]:
            k = i
    v = x[a]
    x[a] = x[k]
    x[k] = v
    for i in range(a + 1, a + m):
        v = x[i]
        if x[i - 1] <= v:
            continue
        j = i
        while True:
            x[j] = x[j - 1]
            j -= 1
            if x[j - 1] <= v:
                break
        x[j] = v


@numba.njit(cache=True, error_model="numpy")
def radix_pass(x, xa, y, ya, m, nb, c, sh, mask):
    """One radix pass of x[xa:xa+m] into y[ya:] by digit (word >> sh) & mask; afterwards c[b] is the end of sub-bucket b. Returns the
    size of the biggest"""
    for b in range(nb + 1):
        c[b] = 0
    for p in range(m):
        c[np.int64((x[xa + p] >> U64(sh)) & mask) + 1] += 1
    most = 0
    for b in range(nb):
        most = max(most, c[b + 1])
        c[b + 1] += c[b]
    for p in range(m):
        v = x[xa + p]
        dd = np.int64((v >> U64(sh)) & mask)
        y[ya + c[dd]] = v
        c[dd] += 1

    return most


@numba.njit(cache=True, error_model="numpy")
def sort_rest(y, ya, m, nb, most, c):
    """After a radix pass into y[ya:ya+m] (c[b] = end of sub-bucket b): crowded sub-buckets sorted whole (packed words sort by key,
    then index), then one insertion sort over the nearly sorted result"""
    if most > INSERTION_MAX:
        s = 0
        for b in range(nb):
            e = c[b]
            if e - s > INSERTION_MAX:
                y[ya + s:ya + e].sort()
            s = e
    b = 0
    while c[b] == 0:
        b += 1
    insertion_sort_sentinel(y, ya, m, c[b])


@numba.njit(cache=True, error_model="numpy")
def put_ranks(pool, rb, y, ya, n, I, imask, first):
    """The min rank - 1 (within the bucket) of each of the n sorted words to its slot: first plus the position of the first word with
    the same key bits"""
    prev = y[ya] >> U64(I)
    at = first
    for v in range(n):
        w = y[ya + v]
        if (w >> U64(I)) != prev:
            prev = w >> U64(I)
            at = first + v
        store_u32(pool, rb + 4 * np.int64(w & imask), at)


@numba.njit(cache=True, error_model="numpy")
def rank_piece(pool, rb, xs, xa, n, bits, I, imask, first, pc, cnt):
    """One piece of n words in xs[xa:] (key bits below `bits`): sorted by its next digit into pc, then ranked"""
    if n == 1 or bits == 0:
        for p in range(n):
            pc[p] = xs[xa + p]
    else:
        b2 = min(bits, bit_width(U64(n)))
        s2 = bits - b2
        mask2 = (U64(1) << U64(b2)) - U64(1)
        nb2 = np.int64(mask2) + 1
        c = cnt if nb2 + 1 <= len(cnt) else np.empty(nb2 + 1, dtype=np.uint32)
        most = radix_pass(xs, xa, pc, 0, n, nb2, c, I + s2, mask2)
        if s2 > 0:
            sort_rest(pc, 0, n, nb2, most, c)
    put_ranks(pool, rb, pc, 0, n, I, imask, first)


@numba.njit(cache=True, error_model="numpy")
def rank_sub(pool, rb, xs, xa, n, bits, I, imask, first, sb, bnd2, pb, cnt):
    """A sub-bucket of n words in xs[xa:]: cut by its next key bits into pieces of ~2^PIECE_BITS (words keeping the bits below the
    cut), each ranked by rank_piece; a small sub-bucket is one piece"""
    if bits == 0 or bit_width(U64(n)) <= PIECE_BITS + 2:
        rank_piece(pool, rb, xs, xa, n, bits, I, imask, first, pb, cnt)
        return
    b2 = min(bits, bit_width(U64(n)) - PIECE_BITS)
    s2 = bits - b2
    sh = U64(I + s2)
    mask2 = (U64(1) << U64(b2)) - U64(1)
    keep = ~(mask2 << sh)
    nb2 = np.int64(mask2) + 1
    c2 = bnd2 if nb2 + 1 <= len(bnd2) else np.empty(nb2 + 1, dtype=np.uint32)
    for b in range(nb2 + 1):
        c2[b] = 0
    for p in range(n):
        c2[np.int64((xs[xa + p] >> sh) & mask2) + 1] += 1
    for b in range(nb2):
        c2[b + 1] += c2[b]
    for p in range(n):
        v = xs[xa + p]
        dd = np.int64((v >> sh) & mask2)
        sb[c2[dd]] = v & keep
        c2[dd] += 1
    s = 0
    for b in range(nb2):
        e = c2[b]
        if e > s:
            rank_piece(pool, rb, sb, s, e - s, s2, I, imask, first + s, pb, cnt)
        s = e


@numba.njit(cache=True, error_model="numpy", inline="always")
def get_key(pool, ka, i, m):
    """Key i of a run of m 6-byte slots: one 8-byte load, except the last (its load would reach into the next run)"""
    o = ka + 6 * i
    if i + 1 < m:
        return load_u64(pool, o) & MASK48
    return load_u32(pool, o) | (load_u16(pool, o + 4) << U64(32))


@numba.njit(cache=True, error_model="numpy")
def rank_six(pool, ka, m, t, x, y, cnt, bnd, sb, bnd2, pb):
    """Ranks of a narrow bucket of m keys (t key bits) in 6-byte slots at ka, written over the slots as uint32 (grid_sort.h
    rank_bucket / rank_big_bucket)"""
    I = bit_width(U64(m - 1))
    bw = bit_width(U64(m))
    imask = (~U64(0)) >> U64(64 - I) if I else U64(0)
    if bw > PIECE_BITS + 2:
        b1 = min(t, max(min(SUB_BITS, bw - PIECE_BITS), t + I - 64))
        s1 = t - b1
        nb1 = np.int64(1) << b1
        top = U64(nb1 - 1)
        c1 = bnd if nb1 + 1 <= len(bnd) else np.empty(nb1 + 1, dtype=np.uint32)
        for b in range(nb1 + 1):
            c1[b] = 0
        for i in range(m):
            c1[np.int64((get_key(pool, ka, i, m) >> U64(s1)) & top) + 1] += 1
        for b in range(nb1):
            c1[b + 1] += c1[b]
        low = (~U64(0)) >> U64(64 - s1) if s1 else U64(0)
        for i in range(m):
            k = get_key(pool, ka, i, m)
            dd = np.int64(k >> U64(s1))
            x[c1[dd]] = ((k & low) << U64(I)) | U64(i)
            c1[dd] += 1
        s = 0
        for b in range(nb1):
            e = c1[b]
            if e > s:
                rank_sub(pool, ka, x, s, e - s, s1, I, imask, s, sb, bnd2, pb, cnt)
            s = e
        return
    want = min(TOP_BITS, bw)
    shift = t - want if t > want else 0
    nb = np.int64(1) << (t - shift)
    mask = U64(nb - 1)
    for b in range(nb + 1):
        cnt[b] = 0
    for i in range(m):
        cnt[np.int64((get_key(pool, ka, i, m) >> U64(shift)) & mask) + 1] += 1
    most = 0
    for b in range(nb):
        most = max(most, cnt[b + 1])
        cnt[b + 1] += cnt[b]
    for i in range(m):
        k = get_key(pool, ka, i, m)
        dd = np.int64(k >> U64(shift))
        y[cnt[dd]] = (k << U64(I)) | U64(i)
        cnt[dd] += 1
    if m > 1 and shift > 0:
        sort_rest(y, 0, m, nb, most, cnt)
    put_ranks(pool, ka, y, 0, m, I, imask, 0)


@numba.njit(cache=True, error_model="numpy")
def rank_wide(pool, ka, m):
    """Ranks of a bucket of m whole keys in 8-byte slots at ka (the catch-alls, buckets wider than 48 bits), over the slots as uint32"""
    keys = np.empty(m, dtype=np.uint64)
    for i in range(m):
        keys[i] = load_u64(pool, ka + 8 * i)
    o = np.argsort(keys, kind="mergesort")
    at = 0
    for v in range(m):
        if v > 0 and keys[o[v]] != keys[o[v - 1]]:
            at = v
        store_u32(pool, ka + 4 * o[v], at)


@numba.njit(parallel=True, cache=True, error_model="numpy")
def rank_units(pool, start, tot, addr, wide, width, d0, d1, nunits, unit, xb, yb, cntb, bndb, sbb, bnd2b, pbb):
    """Stage 5: rank buckets [d0, d1), a run of about `unit` entries' buckets at a time"""
    s0 = start[d0]
    for u in numba.prange(nunits):
        t = numba.get_thread_id()
        e0 = d0 + np.searchsorted(start[d0:d1], s0 + u * unit, side="left")
        e1 = d0 + np.searchsorted(start[d0:d1], s0 + (u + 1) * unit, side="left")
        for d in range(e0, e1):
            m = tot[d]
            if m == 0:
                continue
            if wide[d]:
                rank_wide(pool, addr[d], m)
            elif m <= xb.shape[1]:
                rank_six(pool, addr[d], m, width[d], xb[t], yb[t], cntb[t], bndb[t], sbb[t], bnd2b[t], pbb[t])
            else:
                rank_six(pool, addr[d], m, width[d], np.empty(m, dtype=np.uint64), np.empty(m, dtype=np.uint64), cntb[t], bndb[t],
                         np.empty(m, dtype=np.uint64), bnd2b[t], np.empty(m, dtype=np.uint64))


@numba.njit(cache=True, error_model="numpy")
def pull_ranks(bc, row, s, pool, rp, start, rk):
    """The ranks of one row's entries in position order from their buckets' runs (-1 if skipped)"""
    for jj in range(s):
        d = np.int64(bc[row + jj])
        if d == SKIP:
            rk[jj] = -1
            continue
        rk[jj] = np.int64(load_u32(pool, rp[d])) + start[d]
        rp[d] += 4


@numba.njit(parallel=True, cache=True, error_model="numpy")
def sum_chunks(mode, blocks, lam, toff, offsets, sizes, starts, a, b, net, c1, c2, sgn, cb0, cb1, ci0, ci1, lo, tc, ncell, nb, cmap,
               use_ids, d0, d1, kmin, kend, bc, cnt, addr, start, pool, kbuf, ixb, rpb, rkb, row_sum, row_cnt, acc):
    """Stage 6: integer rank sums and counts of the entries of buckets [d0, d1), added to their rows (a chunk's rows are its own) and
    to each thread's column sums (sum at 2 j, count at 2 j + 1, added up by the caller): with use_ids each row's ranks pulled first,
    then summed without branches (grid_sums.h sum_chunk); else the row's keys in [kmin, kend] compacted first and their buckets
    recomputed (grid_passes.h sum_chunk_range)"""
    for ch in numba.prange(len(cb0)):
        t = numba.get_thread_id()
        kb = kbuf[t]
        ix = ixb[t]
        rp = rpb[t]
        rk = rkb[t]
        sc = acc[t]
        for d in range(d0, d1):
            rp[d] = addr[d] + 4 * np.int64(cnt[ch, d])
        for blk in range(cb0[ch], cb1[ch]):
            s = sizes[blk]
            st = starts[blk]
            off = offsets[blk]
            for ii in range(ci0[ch], min(ci1[ch], s)):
                if not use_ids:
                    fill_keys(mode, blocks, lam, off, toff[blk], s, st, ii, a, b, net, c1, c2, sgn, kb)
                    rs = np.int64(0)
                    n = compact_range(kb, s, kmin, kend, ix)
                    for q in range(n):
                        jj = ix[q]
                        d = locate(kb[jj], lo, tc, ncell, nb, cmap)
                        r = np.int64(load_u32(pool, rp[d])) + start[d]
                        rp[d] += 4
                        rs += r
                        sc[2 * (st + jj)] += r
                        sc[2 * (st + jj) + 1] += 1
                    row_sum[st + ii] += rs
                    row_cnt[st + ii] += n
                    continue
                pull_ranks(bc, off + ii * s, s, pool, rp, start, rk)
                rs = np.int64(0)
                rc = np.int64(0)
                for jj in range(s):
                    k = rk[jj]
                    keep = ~(k >> 63)
                    v = k & keep
                    one = keep & 1
                    rs += v
                    rc += one
                    sc[2 * (st + jj)] += v
                    sc[2 * (st + jj) + 1] += one
                row_sum[st + ii] += rs
                row_cnt[st + ii] += rc


class BigWork:
    """Buffers of the big-grid kernel kept from one call to the next (new memory is slow to first touch); bucket ids only when
    stored (one pass)"""

    def __init__(self, layout, threads, passes):
        self.threads = threads
        self.passes = passes
        self.chunks = make_chunks(layout.sizes, threads * CHUNKS_PER_THREAD)
        nch = len(self.chunks[0])
        nbmax = IDS_MAX + 2
        mb = int(layout.sizes.max())
        self.bc = np.empty(layout.total if passes == 1 else 1, dtype=np.uint16)
        self.kbuf = np.empty((threads, mb), dtype=np.uint64)
        self.rk = np.empty((threads, mb), dtype=np.int64)
        self.ix = np.empty((threads, mb), dtype=np.int64)
        self.tot = np.empty(nbmax, dtype=np.int64)
        self.start = np.empty(nbmax + 1, dtype=np.int64)
        self.addr = np.empty(nbmax, dtype=np.int64)
        self.wide = np.empty(nbmax, dtype=np.uint8)
        self.cmap = np.empty((1 << TABLE_BITS) + 1, dtype=np.uint16)
        self.base = np.zeros(nbmax, dtype=np.uint64)
        self.width = np.zeros(nbmax, dtype=np.int64)
        self.xb = np.empty((threads, BUF_ENTRIES), dtype=np.uint64)
        self.yb = np.empty((threads, BUF_ENTRIES), dtype=np.uint64)
        self.sbb = np.empty((threads, BUF_ENTRIES), dtype=np.uint64)
        self.pbb = np.empty((threads, BUF_ENTRIES), dtype=np.uint64)
        self.cntb = np.empty((threads, (1 << TOP_BITS) + 1), dtype=np.uint32)
        self.bndb = np.empty((threads, (1 << 12) + 1), dtype=np.uint32)
        self.bnd2b = np.empty((threads, (1 << 12) + 1), dtype=np.uint32)
        self.acc = np.empty((threads, 2 * layout.n), dtype=np.int64)
        self.pool = np.empty(0, dtype=np.uint8)
        self.nch = nch
        self.nb_room = 0
        self.room(2 * BUCKETS_MAX + 2)
        self.clock = {}

    def room(self, NB):
        """Per-bucket buffers for NB buckets (kept, grown when a grid has more)"""
        if NB <= self.nb_room:
            return
        self.nb_room = NB
        t = self.threads
        self.cnt = np.empty((self.nch, NB), dtype=np.uint32)
        self.cur = np.empty((t, NB), dtype=np.int64)
        self.r0 = np.empty((t, NB), dtype=np.int64)
        self.stage = np.empty((t, NB * 64 + 64), dtype=np.uint8)
        self.rp = np.empty((t, NB), dtype=np.int64)

    def pool_bytes(self, nbytes):
        if len(self.pool) < nbytes:
            self.pool = None
            self.pool = np.empty(int(nbytes * 1.05) + 4096, dtype=np.uint8)
        return self.pool


class KeySource:
    """What the stages make each grid's keys from: Q = (a b) / F of the blocks (mode 0) or Λ's tiles and the per-cell key parts c1, c2
    (mode 1, memory mode); the arrays of the other mode are placeholders"""

    def __init__(self, layout, a=None, b=None, net=False, c1=None, c2=None, sgn=1):
        self.mode = 0 if layout.lam is None else 1
        none_f = np.zeros(1)
        none_i = np.zeros(1, dtype=np.int64)
        self.blocks = layout.blocks if self.mode == 0 else none_f
        self.lam = layout.lam.bytes if self.mode == 1 else np.zeros(8, dtype=np.uint8)
        self.toff = layout.lam.toff if self.mode == 1 else none_i
        self.a = a if a is not None else none_f
        self.b = b if b is not None else none_f
        self.net = bool(net)
        self.c1 = c1 if c1 is not None else none_i
        self.c2 = c2 if c2 is not None else none_i
        self.sgn = int(sgn)

    def args(self, layout):
        return (self.mode, self.blocks, self.lam, self.toff, layout.offsets, layout.sizes, layout.starts, self.a, self.b, self.net, self.c1,
                self.c2, self.sgn)


def tick(work, name, t0):
    t1 = time.perf_counter()
    work.clock[name] = work.clock.get(name, 0.0) + t1 - t0
    return t1


def key_range(lo, tc, ncell, nb, base, d0, d1):
    """The keys of buckets [d0, d1) as an inclusive range [kmin, kend] (grid_passes.h range_first)"""
    top = (1 << 64) - 1

    def first(d):
        if d == 0:
            return 0
        if d <= nb:
            return int(lo) + int(base[d])
        if d == nb + 1:
            return min(int(lo) + (int(ncell) << int(tc)), top + 1)
        return top + 1

    return np.uint64(first(d0)), np.uint64(max(first(d1) - 1, 0))


def cut_ranges(tot, wide, NB, cap6):
    """Bucket ranges of at most cap6 narrow entries (a bigger bucket alone), cut only at narrow, non-empty buckets
    (grid_passes.h cut_ranges)"""
    edges = [0]
    filled = 0
    for d in range(NB):
        e = 0 if wide[d] else int(tot[d])
        if filled + e > cap6 and filled > 0:
            edges.append(d)
            filled = 0
        filled += e
    edges.append(NB)

    return edges


def rank_grid_big(layout, work, src):
    """Integer rank sums and counts of one grid (row sums, row counts, column sums, column counts in layout order) and its K"""
    threads = work.threads
    cb0, cb1, ci0, ci1, whole = work.chunks
    nch = len(cb0)
    cap = layout.total
    sa = src.args(layout)
    t0 = time.perf_counter()

    step = max(SAMPLE_STEP, (cap >> RANK_SAMPLE_BITS) | 1)
    parts = threads
    lo = np.empty(parts, dtype=np.uint64)
    hi = np.empty(parts, dtype=np.uint64)
    sample_range(*sa, step, parts, lo, hi)
    klo = lo.min()
    khi = hi.max()
    nb = 0
    tc = 0
    ncell = 0
    if klo <= khi:
        rng = int(khi - klo).bit_length()
        tc = rng - TABLE_BITS if rng > TABLE_BITS else 0
        ncell = (int(khi - klo) >> tc) + 1
        hist = np.empty((parts, ncell), dtype=np.int64)
        sample_cells(*sa, step, parts, klo, tc, hist)
        nb = count_buckets(hist, cap, tc, work.cmap, work.base, work.width)
        if nb > IDS_MAX:
            nb = equal_width(work, cap, rng, tc, ncell)
    if nb == 0:
        klo = np.uint64(0)
        tc = 0
        ncell = 0
    NB = nb + 2
    work.room(NB)
    buckets = (klo, tc, ncell, nb, work.cmap)
    t0 = tick(work, "sample", t0)

    use_ids = work.passes == 1
    count_chunks(*sa, cb0, cb1, ci0, ci1, *buckets, use_ids, work.bc, work.cnt, work.kbuf)
    t0 = tick(work, "count", t0)
    split_buckets(work.cnt, nch, NB, work.tot)
    bucket_starts(work.tot, work.width, nb, work.start, work.wide)
    K = int(work.start[NB])
    if use_ids:
        edges = [0, NB]
    else:
        cap6 = cap // work.passes + min(cap // (PASS_SLACK_DIV * work.passes), PASS_SLACK_MAX) + 1
        edges = cut_ranges(work.tot, work.wide, NB, cap6)
    n = layout.n
    row_sum = np.zeros(n, dtype=np.int64)
    row_cnt = np.zeros(n, dtype=np.int64)
    work.acc[:] = 0
    t0 = tick(work, "split", t0)

    for r in range(len(edges) - 1):
        d0, d1 = edges[r], edges[r + 1]
        E = int(work.start[d1] - work.start[d0])
        if E == 0:
            continue
        kmin, kend = key_range(klo, tc, ncell, nb, work.base, d0, d1)
        pool = work.pool_bytes(storage(work.tot, work.wide, d0, d1, work.addr))
        place_chunks(*sa, cb0, cb1, ci0, ci1, *buckets, work.base, use_ids, d0, d1, kmin, kend, work.bc, work.cnt, work.addr, work.wide,
                     pool, work.kbuf, work.ix, work.cur, work.r0, work.stage)
        t0 = tick(work, "place", t0)
        unit = max(1, E // (RANK_UNITS * threads))
        rank_units(pool, work.start, work.tot, work.addr, work.wide, work.width, d0, d1, -(-E // unit), unit, work.xb, work.yb, work.cntb,
                   work.bndb, work.sbb, work.bnd2b, work.pbb)
        t0 = tick(work, "rank", t0)
        sum_chunks(*sa, cb0, cb1, ci0, ci1, *buckets, use_ids, d0, d1, kmin, kend, work.bc, work.cnt, work.addr, work.start, pool,
                   work.kbuf, work.ix, work.rp, work.rk, row_sum, row_cnt, work.acc)
        t0 = tick(work, "sum", t0)
    tot = work.acc.sum(axis=0)

    return row_sum, row_cnt, tot[0::2].copy(), tot[1::2].copy(), K


def equal_width(work, cap, rng, tc, ncell):
    """Equal-width buckets in the cell table when equal-count ones would be too many (grid_buckets.h make_buckets): 2^b1 buckets of
    2^t keys, t >= tc"""
    bucket_bits = max(B1_MIN, min(B1_MAX, int(cap).bit_length() - FILL_BITS))
    b1 = min(rng, min(B1_LIMIT, max(bucket_bits, rng - NARROW_BITS)))
    t = rng - b1
    h = np.arange(ncell, dtype=np.int64)
    work.cmap[:ncell] = 1 + (h >> (t - tc))
    nb = int(work.cmap[ncell - 1])
    work.base[1:nb + 1] = (np.arange(nb, dtype=np.uint64) << np.uint64(t))
    work.width[1:nb + 1] = t

    return nb


def big_work(layout, threads, passes=1):
    """The layout's BigWork for this many threads and passes, made once"""
    if layout.work is None:
        layout.work = {}
    w = layout.work.get("big")
    if w is None or w.threads != threads or w.passes != passes:
        layout.work.pop("big", None)
        w = BigWork(layout, threads, passes)
        layout.work["big"] = w
    return w


def run_grids(layout, work, sources, sums, K):
    """Rank the grids of sources (a function of the grid number giving its KeySource) into sums and K, with dynamic scheduling"""
    old = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(1)
    try:
        for g in range(len(K)):
            rs, rc, cs, cc, k = rank_grid_big(layout, work, sources(g))
            sums[0][g] = rs
            sums[1][g] = rc
            sums[2][g] = cs
            sums[3][g] = cc
            K[g] = k
    finally:
        numba.set_parallel_chunksize(old)
    if PHASES:
        print("  big kernel phases (s): " + ", ".join(f"{k} {v:.2f}" for k, v in work.clock.items()), flush=True)


def rank_grids_big(layout, A, B, lig, rec, threads, sums, K):
    """Rank every grid of the exact kernel into sums (row sums, row counts, column sums, column counts; grid x cell) and K"""
    numba.set_num_threads(threads)
    work = big_work(layout, threads)
    ones = np.ones(layout.n)
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)

    def sources(g):
        net = bool(lig[g] < 0)
        return KeySource(layout, ones if net else At[lig[g]], ones if net else Bc[rec[g]], net)

    run_grids(layout, work, sources, sums, K)


def rank_grids_lambda(layout, A, B, lig, rec, threads, passes, key_parts):
    """Rank every grid in memory mode (keys from Λ's tiles, in `passes` ranges of buckets); key_parts(g, net, a, b) gives a grid's c1,
    c2. Returns sums and K as rank_grids_big fills them"""
    numba.set_num_threads(threads)
    G = len(lig)
    sums = [np.zeros((G, layout.n), dtype=np.int64) for _ in range(4)]
    K = np.zeros(G, dtype=np.int64)
    work = big_work(layout, threads, passes)
    ones = np.ones(layout.n)
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)

    def sources(g):
        net = bool(lig[g] < 0)
        c1, c2 = key_parts(net, ones if net else At[lig[g]], ones if net else Bc[rec[g]])
        return KeySource(layout, c1=c1, c2=c2, sgn=-1 if net else 1)

    run_grids(layout, work, sources, sums, K)

    return sums, K
