"""Value buckets of grid entries for the GPU backend (kernel_gpu); the CPU kernels make their own in the shared C++ core

As the R package's src/core/grid_common.h and the bucket table of src/core/screen.h: an entry's order-preserving uint64 key
(sortable_key of Q = (a b) / F, 0 for a skipped entry: the diagonal, 0, NaN); from a sample of the keys (every step-th entry of
each block, counted column-major from the block's first), the sampled key range is cut into 2^COARSE_BITS coarse cells, and each
cell into the power of two of equal-width sub-buckets nearest above its sampled share of NB_TARGET buckets (at most IDS_MAX);
keys outside the sampled range go to two catch-alls, 0 and nb + 1. Built in integers by the core (make_buckets), so the same on
every thread and computer.
"""
import numpy as np

from hypercom import _core

NB_TARGET = 32768
COARSE_BITS = 12
SAMPLE_MIN = 1 << 16
SCREEN_SAMPLE_BITS = 20
SAMPLE_STEP = 61
IDS_MAX = 65533
SKIP = 0xFFFF
U64 = np.uint64

assert _core.COARSE_CELLS == 1 << COARSE_BITS


def sample_step(total):
    """Every step-th entry of a block goes into the bucket sample: 61, or more often for small grids, less often for big ones"""
    return max(max(1, min(SAMPLE_STEP, total // SAMPLE_MIN)), (total >> SCREEN_SAMPLE_BITS) | 1)


def sample_count(sizes, step):
    """Each block's first sample index (column-major multiples of step in its s^2 entries) and the total"""
    s2 = np.asarray(sizes, dtype=np.int64) ** 2
    return np.concatenate([[0], np.cumsum((s2 + step - 1) // step)]).astype(np.int64)


def make_buckets(skeys, n_sampled, cell_base, cell_shift):
    """The bucket table from the sampled keys (0 = not sampled): lo, cshift, mask, ncoarse and nb; cell_base / cell_shift filled"""
    keys = np.ascontiguousarray(skeys[:n_sampled], dtype=np.uint64)
    lo, cshift, mask, ncoarse, nb = _core.make_buckets(keys, cell_base, cell_shift)

    return U64(lo), int(cshift), U64(mask), int(ncoarse), int(nb)
