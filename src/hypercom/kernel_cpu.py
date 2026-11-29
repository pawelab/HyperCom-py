"""Grid kernel on the CPU: exact min ranks of a cell x cell grid and each cell's mean rank as sender and receiver

For a ligand l and one receptor subunit r the grid is Q[i, j] = (F[i, l] * F[r, j]) / F[i, j] over the cells of one sample (F
the influence matrix; Q = F for the network score). The diagonal, zeros and NaN are skipped. The K remaining entries of all samples
are ranked together, percent rank (min rank - 1) / (K - 1); a cell's sender score is the mean over its row, its receiver score the
mean over its column, each as its exact integer rank sum divided once.

The kernel is the R package's, from the shared C++ core (hypercom._core; hypercom-core, vendored in csrc/core and in R's src/core):
the same source, so the same scores bit for bit as R on the same computer. It takes A and B in R's column-major (Fortran) order,
int32 sample ids from 1 and gene columns, and fills cell x grid arrays.
"""
import numpy as np

from hypercom import _core


def rank_mean(rank_sum, count, denom):
    """Divide exact rank sums once, as the R package does

    `rank_mean` returns each score as one correctly rounded division of its integer rank sum by count x (K - 1)

    This function takes the integer sums of (min rank - 1), the valid entries counted and K - 1, and returns sum / (count x (K - 1)):
    both operands are exact while count x K < 2^53, so the score is the same on every computer and equal to R's (src/core/grid_sums.h).
    No valid entry gives NaN. The GPU backend divides its sums with it.

    Args:
        rank_sum: An int64 array of rank sums
        count: An int64 array of valid entries
        denom: A float64, the grid's valid entries minus 1
    Returns:
        A float64 array of scores
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return rank_sum.astype(np.float64) / (count.astype(np.float64) * denom)


def core_inputs(A, B, lig, rec):
    """A and B in Fortran order (no copy when they are) and the int32 gene columns the core takes"""
    return (np.asfortranarray(A, dtype=np.float64), np.asfortranarray(B, dtype=np.float64), np.ascontiguousarray(lig, dtype=np.int32),
            np.ascontiguousarray(rec, dtype=np.int32))


def score_grids_cpu(layout, A, B, lig, rec, threads, passes=1):
    """Score many grids on the CPU

    `score_grids_cpu` returns the sender and receiver scores of a list of grids

    Args:
        layout: A GridLayout from score.make_layout
        A: A float64 cell x ligand array in layout order
        B: A float64 receptor x cell array in layout order
        lig: An integer array of the column of A of each grid, -1 for the network score
        rec: An integer array of the row of B of each grid, -1 for the network score
        threads: An integer number of threads
        passes: An integer number of passes for a big grid on several threads (the same scores at any)
    Returns:
        A tuple of two float64 cell x grid arrays (Fortran order), sender and receiver, in layout order
    """
    A, B, lig, rec = core_inputs(A, B, lig, rec)
    sender = np.zeros((layout.n, len(lig)), order="F")
    receiver = np.zeros((layout.n, len(lig)), order="F")
    _core.score_blocks(layout.blocks, A, B, layout.sample_ids, lig, rec, threads, passes, sender, receiver)

    return sender, receiver
