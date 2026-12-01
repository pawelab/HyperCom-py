"""Grid screening on the CPU: bounds of the sender and receiver scores of cell x cell grids without ranking them

The R package's screening kernel from the shared C++ core (hypercom._core; src/core/screen.h), so the bounds are R's to the bit.
Each entry Q = (a b) / F of a within-sample block (the kernel's expression and skipped entries) is placed in a value bucket of its
order-preserving key. With S_d the entries in the buckets below bucket d, an entry of bucket d has min rank - 1 in [S_d, S_{d+1} - 1],
so integer sums of these bounds over a cell's row (sender) or column (receiver), divided as the kernel divides, bound its score.
Teams of threads as small as their bucket ids (2 B per entry) fit id_budget bytes together, as R sets it (id_budget). The ids can be
kept from one call to the next (keep_ids; release frees them): new memory is slow to first touch.
"""
import numpy as np

from hypercom import _core
from hypercom import kernel_cpu

NAMES = ["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"]


def id_budget(entries, tiles):
    """Bytes of bucket ids all teams may hold at once, as R's screen_grids sets it: 8 B per entry beside the blocks (2 B beside
    memory mode's tiles), at least 2^27"""
    return float(max(2 ** 27, (2 if tiles else 8) * entries))


def write_bounds(row_lo, row_hi, row_cnt, col3, sizes, row_sample, denom, slo, shi, rlo, rhi, c0, c1):
    """Divide the integer bound sums as the kernel divides: lo = sum / (count (K - 1)), hi = (sum - count) / (count (K - 1)); cells
    c0 to c1 (the GPU backend)"""
    cells = slice(c0, c1)
    rc = row_cnt[cells]
    cc = np.asarray(sizes)[np.asarray(row_sample)[cells]] - col3[3 * c0 + 2:3 * c1:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = rc.astype(np.float64) * denom
        slo[cells] = row_lo[cells].astype(np.float64) / d
        shi[cells] = (row_hi[cells] - rc).astype(np.float64) / d
        d = cc.astype(np.float64) * denom
        rlo[cells] = col3[3 * c0:3 * c1:3].astype(np.float64) / d
        rhi[cells] = (col3[3 * c0 + 1:3 * c1:3] - cc).astype(np.float64) / d


def screen_blocks(layout, A, B, lig, rec, threads, keep_ids=False):
    """Bound the sender and receiver scores of many grids (exact blocks); four cell x grid arrays (Fortran order) in layout order"""
    A, B, lig, rec = kernel_cpu.core_inputs(A, B, lig, rec)
    out = [np.empty((layout.n, len(lig)), order="F") for _ in range(4)]
    _core.screen_blocks(layout.blocks, A, B, layout.sample_ids, lig, rec, threads, id_budget(layout.total, False), keep_ids, *out)

    return dict(zip(NAMES, out, strict=True))


def release():
    """Free the bucket ids screening kept (keep_ids)"""
    _core.screen_release()
