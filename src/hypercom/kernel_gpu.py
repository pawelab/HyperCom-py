"""Grid kernel on an NVIDIA GPU (CuPy): the same exact ranks and int64 sums as kernel_cpu, so the same scores bit for bit

Per grid and sample, Q = (a b') / F as separate IEEE multiply and divide kernels (no fused multiply-add), the diagonal, zeros and
NaN set to NaN; the valid values are sorted (CuPy / CUB), each entry's min rank is `searchsorted(sorted, q, "left")` in position
order, and ranks are summed per row and column in int64 on the GPU. Only the sums come back; scores are divided on the CPU as in
kernel_cpu. Memory: the influence blocks (8 B per entry) stay on the GPU; each grid needs about 40 B per entry more. Grids that do
not fit are scored on the CPU. The memory pool is capped at MEMORY_FRACTION of the card.
"""
import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

from hypercom import kernel_cpu

MEMORY_FRACTION = 0.8
BYTES_PER_ENTRY = 40


def gpu_available():
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def gpu_budget():
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    pool.set_limit(fraction=MEMORY_FRACTION)

    return int(min(free + pool.free_bytes(), MEMORY_FRACTION * total))


def upload_layout(layout):
    if layout.gpu is None:
        layout.gpu = {"blocks": cp.asarray(layout.blocks)}

    return layout.gpu


def rank_grid_gpu(layout, a, b, net):
    """Score one grid on the GPU

    `rank_grid_gpu` returns the int64 row and column rank sums and valid counts of one grid, and its number of valid entries

    Args:
        layout: A GridLayout whose blocks are on the GPU (upload_layout)
        a: A CuPy float64 array of F[cell, ligand] in layout order
        b: A CuPy float64 array of F[receptor, cell] in layout order
        net: A boolean, True for the network score (Q = F)
    Returns:
        A tuple of NumPy int64 arrays row_sum, row_cnt, col_sum, col_cnt (layout order) and the integer K
    """
    g = layout.gpu
    q = cp.empty(layout.total, dtype=cp.float64)
    for s, m in enumerate(layout.sizes):
        off = int(layout.offsets[s])
        st = int(layout.starts[s])
        Fs = g["blocks"][off:off + m * m].reshape(m, m)
        Qs = q[off:off + m * m].reshape(m, m)
        if net:
            Qs[...] = Fs
        else:
            cp.divide(cp.multiply(a[st:st + m, None], b[None, st:st + m]), Fs, out=Qs)
        Qs[Qs == 0] = cp.nan
        cp.fill_diagonal(Qs, cp.nan)
    valid = ~cp.isnan(q)
    sorted_q = cp.sort(q[valid])
    K = int(sorted_q.size)
    ranks = cp.where(valid, cp.searchsorted(sorted_q, q, side="left"), 0).astype(cp.int64)
    del sorted_q, q

    n = layout.n
    row_sum = cp.empty(n, dtype=cp.int64)
    row_cnt = cp.empty(n, dtype=cp.int64)
    col_sum = cp.empty(n, dtype=cp.int64)
    col_cnt = cp.empty(n, dtype=cp.int64)
    for s, m in enumerate(layout.sizes):
        off = int(layout.offsets[s])
        st = int(layout.starts[s])
        R = ranks[off:off + m * m].reshape(m, m)
        V = valid[off:off + m * m].reshape(m, m)
        row_sum[st:st + m] = R.sum(axis=1)
        col_sum[st:st + m] = R.sum(axis=0)
        row_cnt[st:st + m] = V.sum(axis=1)
        col_cnt[st:st + m] = V.sum(axis=0)

    return row_sum.get(), row_cnt.get(), col_sum.get(), col_cnt.get(), K


def score_grids_gpu(layout, A, B, lig, rec, threads):
    """Score many grids on the GPU

    `score_grids_gpu` returns the sender and receiver scores of a list of grids

    This function takes the same arguments as kernel_cpu.score_grids_cpu and gives the same scores. When the grids do not fit the
    GPU's memory it scores them on the CPU, with a message.

    Args:
        layout: A GridLayout from score.make_layout
        A: A float64 cell x ligand array in layout order
        B: A float64 receptor x cell array in layout order
        lig: An integer array of the column of A of each grid, -1 for the network score
        rec: An integer array of the row of B of each grid, -1 for the network score
        threads: An integer number of threads for the CPU fallback
    Returns:
        A tuple of two float64 cell x grid arrays, sender and receiver, in layout order
    """
    need = layout.total * (8 + BYTES_PER_ENTRY)
    if layout.gpu is None and need > gpu_budget():
        print(f"  grids of {layout.total} entries need ~{need / 2**30:.1f} GiB on the GPU, more than available: scoring on the CPU")
        return kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads)
    upload_layout(layout)
    A_gpu = cp.asarray(A)
    B_gpu = cp.asarray(B)
    ones = cp.ones(layout.n, dtype=cp.float64)
    n_grids = len(lig)
    sender = np.empty((layout.n, n_grids), dtype=np.float64)
    receiver = np.empty((layout.n, n_grids), dtype=np.float64)
    for k in range(n_grids):
        net = lig[k] < 0
        a = ones if net else cp.ascontiguousarray(A_gpu[:, lig[k]])
        b = ones if net else cp.ascontiguousarray(B_gpu[rec[k], :])
        row_sum, row_cnt, col_sum, col_cnt, K = rank_grid_gpu(layout, a, b, net)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.float64(K - 1)
            sender[:, k] = row_sum / denom / row_cnt
            receiver[:, k] = col_sum / denom / col_cnt

    return sender, receiver
