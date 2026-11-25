"""Value buckets of grid entries, shared by the exact kernel (kernel_cpu), screening (screen_cpu) and memory mode (f2)

As the R package's src/grid_common.h and the bucket table of src/screen_grids.cpp: an entry's order-preserving uint64 key
(sortable_key of Q = (a b) / F, 0 for a skipped entry: the diagonal, 0, NaN); from a sample of the keys (every step-th entry of
each block, counted column-major from the block's first), the sampled key range is cut into 2^COARSE_BITS coarse cells, and each
cell into the power of two of equal-width sub-buckets nearest above its sampled share of NB_TARGET buckets (at most IDS_MAX);
keys outside the sampled range go to two catch-alls, 0 and nb + 1. Built in integers, so the same on every thread and computer.
"""
import numba
import numpy as np
from llvmlite import ir
from numba import types
from numba.extending import intrinsic

NB_TARGET = 32768
COARSE_BITS = 12
SAMPLE_MIN = 1 << 16
SCREEN_SAMPLE_BITS = 20
SAMPLE_STEP = 61
IDS_MAX = 65533
SKIP = 0xFFFF
U64 = np.uint64


@intrinsic
def f64_bits(typingctx, x):
    """The bits of a float64 as a uint64, in a register (a one-element buffer would be hoisted out of a prange and shared)"""
    if x != types.float64:
        return None

    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], ir.IntType(64))

    return types.uint64(types.float64), codegen


def sample_step(total):
    """Every step-th entry of a block goes into the bucket sample: 61, or more often for small grids, less often for big ones"""
    return max(max(1, min(SAMPLE_STEP, total // SAMPLE_MIN)), (total >> SCREEN_SAMPLE_BITS) | 1)


@numba.njit(cache=True, error_model="numpy")
def bit_width(x):
    w = 0
    while x:
        x >>= U64(1)
        w += 1
    return w


@numba.njit(cache=True, error_model="numpy")
def sortable_key(bits):
    """An order-preserving uint64 key of a double's bits: ~u if negative, else u with the sign bit set (never 0 for a number)"""
    if bits >> U64(63):
        return ~bits
    return bits | U64(1 << 63)


@numba.njit(cache=True, error_model="numpy")
def entry_key(blocks, off, s, ii, jj, ai, bj):
    """The key of entry (ii, jj) of a block, 0 for a skipped entry (the diagonal, 0, NaN)"""
    if ii == jj:
        return U64(0)
    v = (ai * bj) / blocks[off + ii * s + jj]
    if v == 0 or np.isnan(v):
        return U64(0)
    return sortable_key(f64_bits(v))


@numba.njit(cache=True, error_model="numpy")
def make_buckets(skeys, n_sampled, cell_base, cell_shift, nb_target=NB_TARGET, nb_max=IDS_MAX):
    """The bucket table from the sampled keys (0 = not sampled): lo, cshift, mask, ncoarse and nb; cell_base / cell_shift filled"""
    lo = ~U64(0)
    hi = U64(0)
    any_key = False
    for k in range(n_sampled):
        x = skeys[k]
        if x != U64(0):
            any_key = True
            lo = min(lo, x)
            hi = max(hi, x)
    if not any_key:
        return U64(0), 0, U64(0), 0, 0
    R = bit_width(hi - lo)
    cshift = R - COARSE_BITS if R > COARSE_BITS else 0
    mask = (U64(1) << U64(cshift)) - U64(1) if cshift else U64(0)
    ncoarse = int((hi - lo) >> U64(cshift)) + 1
    h = np.zeros(ncoarse, dtype=np.uint64)
    for k in range(n_sampled):
        x = skeys[k]
        if x != U64(0):
            h[int((x - lo) >> U64(cshift))] += U64(1)
    total = U64(0)
    for c in range(ncoarse):
        total += h[c]
    scale = max(0, bit_width(total) + 17 - 64)
    tot = total >> U64(scale)
    target = U64(nb_target)
    while True:
        nxt = 1
        for c in range(ncoarse):
            want = (h[c] >> U64(scale)) * target
            t = 0
            while t < cshift and (tot << U64(t)) < want:
                t += 1
            cell_base[c] = U64(nxt)
            cell_shift[c] = U64(cshift - t)
            nxt += 1 << t
        nb = nxt - 1
        if nb <= nb_max or target <= U64(1):
            break
        target = target // U64(2)

    return lo, cshift, mask, ncoarse, nb


@numba.njit(cache=True, error_model="numpy")
def locate(key, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb):
    if key < lo:
        return np.int64(0)
    x = key - lo
    c = x >> U64(cshift)
    if c >= U64(ncoarse):
        return np.int64(nb + 1)
    return np.int64(cell_base[c] + ((x & mask) >> cell_shift[c]))


@numba.njit(cache=True, error_model="numpy")
def sample_count(sizes, step):
    """Each block's first sample index (column-major multiples of step in its s^2 entries) and the total"""
    first = np.empty(len(sizes) + 1, dtype=np.int64)
    first[0] = 0
    for blk in range(len(sizes)):
        s2 = sizes[blk] * sizes[blk]
        first[blk + 1] = first[blk] + (s2 + step - 1) // step
    return first


@numba.njit(cache=True, error_model="numpy")
def sample_one(blocks, offsets, sizes, starts, a, b, step, sfirst, k):
    blk = np.searchsorted(sfirst, k, side="right") - 1
    s = sizes[blk]
    q = (k - sfirst[blk]) * step
    jj = q // s
    ii = q - jj * s
    st = starts[blk]
    return entry_key(blocks, offsets[blk], s, ii, jj, a[st + ii], b[st + jj])
