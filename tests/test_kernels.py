"""The grid kernels on crafted grids: exact ranks vs brute force (ties, Inf, NaN, 0), both thread paths; screening bounds hold the
exact scores; fixlog52 vs high precision; memory-mode ranks vs brute force on its keys, at any number of passes"""
import decimal

import numpy as np
import pytest

from hypercom import buckets
from hypercom import f2
from hypercom import kernel
from hypercom import kernel_big
from hypercom import kernel_cpu
from hypercom import kernel_gpu
from hypercom import score
from hypercom import screen_cpu


def crafted_layout(seed, sizes, choices):
    rng = np.random.default_rng(seed)
    sizes = np.asarray(sizes)
    n = int(sizes.sum())
    layout = score.GridLayout(np.arange(n).astype(str), np.arange(n), np.repeat(np.arange(len(sizes)), sizes), sizes)
    layout.blocks = rng.choice(choices, size=layout.total)
    smooth = rng.random(layout.total) < 0.4
    layout.blocks[smooth] = rng.lognormal(size=int(smooth.sum()))
    layout.order = np.arange(n)
    A = rng.choice([0.0, 1.0, 2.0, 0.5, 3.0], size=(n, 2))
    B = rng.choice([0.0, 1.0, 3.0, 0.5, 7.0], size=(2, n))

    return layout, A, B


def brute_force(layout, a, b, net):
    """Min-rank percent ranks of all valid within-sample entries, and each cell's mean as sender (row) and receiver (column)"""
    qs = []
    for s, m in enumerate(layout.sizes):
        st = layout.starts[s]
        F = layout.blocks[layout.offsets[s]:layout.offsets[s] + m * m].reshape(m, m)
        with np.errstate(all="ignore"):
            Q = F.copy() if net else (a[st:st + m, None] * b[None, st:st + m]) / F
        Q[np.eye(m, dtype=bool)] = np.nan
        Q[Q == 0] = np.nan
        qs.append(Q)
    flat = np.concatenate([Q.ravel() for Q in qs])
    valid = ~np.isnan(flat)
    v = flat[valid]
    ranks = np.full(flat.shape, np.nan)
    ranks[valid] = np.searchsorted(np.sort(v), v, side="left")
    sender, receiver = [], []
    off = 0
    for m in layout.sizes:
        R = ranks[off:off + m * m].reshape(m, m)
        off += m * m
        with np.errstate(all="ignore"):
            sender.extend(np.nansum(R, axis=1) / (np.sum(~np.isnan(R), axis=1) * (len(v) - 1.0)))
            receiver.extend(np.nansum(R, axis=0) / (np.sum(~np.isnan(R), axis=0) * (len(v) - 1.0)))

    return np.array(sender), np.array(receiver)


CHOICES = [0.0, 0.25, 0.5, 1.0, np.inf, np.nan, 2.0, 3.0, 1e-300, 1e300]


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("path", ["small", "big"])
def test_exact_kernel_vs_brute_force(seed, path, monkeypatch):
    layout, A, B = crafted_layout(seed, [40, 1, 23, 9], CHOICES)
    if path == "big":
        monkeypatch.setattr(kernel_cpu, "BUDGET", 1)
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    sender, receiver = kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads=3)
    for g in range(3):
        net = lig[g] < 0
        ws, wr = brute_force(layout, np.ones(layout.n) if net else A[:, lig[g]], np.ones(layout.n) if net else B[rec[g]], net)
        assert np.array_equal(sender[:, g], ws, equal_nan=True)
        assert np.array_equal(receiver[:, g], wr, equal_nan=True)


@pytest.mark.parametrize("path", ["small", "big"])
def test_screen_bounds_hold(path, monkeypatch):
    layout, A, B = crafted_layout(5, [60, 2, 31], CHOICES)
    if path == "big":
        monkeypatch.setattr(screen_cpu, "ID_BUDGET", 1)
    lig = np.array([0, 1])
    rec = np.array([1, 0])
    sb = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3)
    sender, receiver = kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads=1)
    with np.errstate(invalid="ignore"):
        for lo, x, hi in [(sb["sender_lo"], sender, sb["sender_hi"]), (sb["receiver_lo"], receiver, sb["receiver_hi"])]:
            ok = ~np.isnan(x)
            assert np.all(lo[ok] <= x[ok] * (1 + 1e-15)) and np.all(x[ok] <= hi[ok] * (1 + 1e-15))


def test_thread_invariance():
    layout, A, B = crafted_layout(3, [300, 1, 180, 90], CHOICES)
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    one = kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads=1)
    sb1 = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=1)
    for threads in [2, 4]:
        many = kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads=threads)
        assert np.array_equal(one[0], many[0], equal_nan=True) and np.array_equal(one[1], many[1], equal_nan=True)
        sb = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=threads)
        assert all(np.array_equal(sb1[k], sb[k], equal_nan=True) for k in sb)


def test_fixlog52_vs_high_precision():
    rng = np.random.default_rng(7)
    xs = np.concatenate([np.exp(rng.uniform(-700, 700, 2000)), rng.random(2000), [5e-324, 2.2e-308, 1.0, 2.0, 1.7976931348623157e308]])
    decimal.getcontext().prec = 60
    for x in xs:
        want = decimal.Decimal(float(x)).ln() * (2 ** 52)
        got = f2.fixlog52(float(x))
        assert abs(decimal.Decimal(int(got)) - want) <= 1, x
    assert f2.fixlog52(1.0) == 0


def test_memory_mode_ranks_vs_keys(fixture_steps, memory_gb):
    """Memory mode ranks exactly by its integer keys, the same at any number of passes"""
    kern = kernel.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern)
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], layout, ["Thbs1", None], ["Sdc4", None])
    results = []
    for passes in [1, 2, 3, 5]:
        layout.passes = passes
        results.append(f2.score_grids_lambda(layout, A, B, lig, rec, threads=2))
    for r in results[1:]:
        assert np.array_equal(r[0], results[0][0]) and np.array_equal(r[1], results[0][1])
    lam = layout.lam
    sh = 52 - lam.p
    for g in range(2):
        net = lig[g] < 0
        c1 = np.empty(layout.n, dtype=np.int64)
        c2 = np.empty(layout.n, dtype=np.int64)
        f2.grid_keys(lam.bytes, layout.row_sample, np.ones(layout.n) if net else A[:, lig[g]], np.ones(layout.n) if net else B[rec[g]], net,
                     sh, lam.base, lam.lD52, lam.kD, c1, c2)
        keys = []
        for s, m in enumerate(layout.sizes):
            st = layout.starts[s]
            K = np.array([[c1[st + i] + c2[st + j] + (-1 if net else 1) * f2.tile_value(lam.bytes, lam.toff[s], i, j) for j in range(m)]
                          for i in range(m)], dtype=np.float64)
            K[np.eye(m, dtype=bool)] = np.nan
            keys.append(K)
        flat = np.concatenate([K.ravel() for K in keys])
        valid = ~np.isnan(flat)
        ranks = np.full(flat.shape, np.nan)
        ranks[valid] = np.searchsorted(np.sort(flat[valid]), flat[valid], side="left")
        off = 0
        sender = []
        for m in layout.sizes:
            R = ranks[off:off + m * m].reshape(m, m)
            off += m * m
            sender.extend(np.nansum(R, axis=1) / ((m - 1) * (valid.sum() - 1.0)))
        assert np.array_equal(results[0][0][:, g], np.array(sender))


def test_bucket_table_limits():
    cell_base = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cell_shift = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    keys = np.zeros(10, dtype=np.uint64)
    lo, cshift, mask, ncoarse, nb = buckets.make_buckets(keys, 10, cell_base, cell_shift)
    assert nb == 0
    assert buckets.locate(np.uint64(1 << 63), np.uint64(lo), cshift, np.uint64(mask), ncoarse, cell_base, cell_shift, nb) == 1
    rng = np.random.default_rng(1)
    keys = rng.integers(1, 2 ** 63, 100000, dtype=np.uint64) | np.uint64(1 << 63)
    lo, cshift, mask, ncoarse, nb = buckets.make_buckets(keys, len(keys), cell_base, cell_shift)
    assert nb <= buckets.IDS_MAX


def big_sums(layout, A, B, lig, rec, threads):
    G = len(lig)
    sums = [np.zeros((G, layout.n), dtype=np.int64) for _ in range(4)]
    K = np.zeros(G, dtype=np.int64)
    layout.work = None
    kernel_big.rank_grids_big(layout, A, B, lig, rec, threads, sums, K)
    return sums, K


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_big_kernel_vs_small(threads):
    """The team kernel (kernel_big) gives the small-grid kernel's integer sums on grids with heavy ties (buckets above 2^12
    entries), Inf, NaN, 0, tiny and huge values, and a sample of one cell"""
    layout, A, B = crafted_layout(11, [420, 1, 260, 37], CHOICES[:5])
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    sums, K = big_sums(layout, A, B, lig, rec, threads)
    layout.work = None
    small, small_K = kernel_cpu.rank_grids(layout, A, B, lig, rec, 1)
    assert np.array_equal(K, small_K)
    assert all(np.array_equal(x, y) for x, y in zip(sums, small))


def test_big_kernel_equal_width(monkeypatch):
    """Equal-width buckets (when equal-count ones would be too many) give the same sums"""
    layout, A, B = crafted_layout(12, [300, 120], CHOICES)
    lig = np.array([0, -1])
    rec = np.array([1, -1])
    want = big_sums(layout, A, B, lig, rec, 4)
    monkeypatch.setattr(kernel_big, "count_buckets", lambda *args: kernel_big.IDS_MAX + 1)
    got = big_sums(layout, A, B, lig, rec, 4)
    assert np.array_equal(want[1], got[1])
    assert all(np.array_equal(x, y) for x, y in zip(want[0], got[0]))


needs_gpu = pytest.mark.skipif(not kernel_gpu.gpu_available(), reason="no GPU")


@needs_gpu
def test_gpu_exact_and_screen_vs_cpu():
    """The GPU's integer rank sums and screening bounds are the CPU's (ties, Inf, NaN, 0, tiny and huge values, a sample of one)"""
    layout, A, B = crafted_layout(13, [300, 1, 180, 37], CHOICES)
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    cpu, cpu_K = kernel_cpu.rank_grids(layout, A, B, lig, rec, 3)
    for permute in [True, False]:
        gpu, gpu_K = kernel_gpu.rank_sums_gpu(layout, A, B, lig, rec, permute)
        assert np.array_equal(cpu_K, gpu_K)
        assert all(np.array_equal(x, y) for x, y in zip(cpu, gpu))
    sb_cpu = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=3)
    sb_gpu = kernel_gpu.screen_grids_gpu(layout, A, B, lig[:2], rec[:2], 3)
    assert all(np.array_equal(sb_cpu[k], sb_gpu[k], equal_nan=True) for k in sb_cpu)


@needs_gpu
def test_gpu_memory_mode_vs_cpu(fixture_steps, memory_gb):
    """Memory mode on the GPU gives the CPU's scores and bounds"""
    kern = kernel.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern)
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], layout, ["Thbs1", "Tgfb1", None], ["Sdc4", "Tgfbr1", None])
    cpu = f2.score_grids_lambda(layout, A, B, lig, rec, 2)
    gpu = f2.score_grids_lambda(layout, A, B, lig, rec, 2, "gpu")
    assert np.array_equal(cpu[0], gpu[0]) and np.array_equal(cpu[1], gpu[1])
    sb_cpu = f2.screen_lambda(layout, A, B, lig[:2], rec[:2], 2)
    sb_gpu = f2.screen_lambda(layout, A, B, lig[:2], rec[:2], 2, "gpu")
    assert all(np.array_equal(sb_cpu[k], sb_gpu[k], equal_nan=True) for k in sb_cpu)


def test_memory_passes():
    """Memory mode takes as few passes as the budget allows, at most 3"""
    K = 1e9
    m = kernel.PASS_MARGIN
    assert kernel.memory_passes(K, m * kernel.memory_mode_bytes(K, 1)) == 1
    assert kernel.memory_passes(K, m * kernel.memory_mode_bytes(K, 2)) == 2
    assert kernel.memory_passes(K, m * kernel.memory_mode_bytes(K, 2) - 1) == 3
    assert kernel.memory_mode_bytes(K, 3) == kernel.kernel_memory(K)["memory"]


def test_screen_chunked_vs_small(monkeypatch):
    """Chunked screening (big grids) bounds equal the side-by-side path's, also when unsampled keys lie 1 below the sampled minimum,
    below 2^63 (negative Q): bucket bounds must stay uint64 between the calls (as int64, key < lo compared as doubles failed)"""
    for craft in [False, True]:
        layout, A, B = crafted_layout(14, [400, 2, 120], CHOICES)
        if craft:
            layout.blocks[:] = -1.0
            s = 400
            F0 = layout.blocks[:s * s].reshape(s, s)
            F0[1::2, :] = np.nextafter(-1.0, 0.0)
            A[:] = 1.0
            B[:] = 1.0
            assert buckets.sample_step(layout.total) == 2
        lig = np.array([0, 1])
        rec = np.array([1, 0])
        monkeypatch.setattr(screen_cpu, "ID_BUDGET", 1 << 40)
        layout.work = None
        small = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3)
        monkeypatch.setattr(screen_cpu, "ID_BUDGET", 1)
        layout.work = None
        chunked = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3)
        assert all(np.array_equal(small[k], chunked[k], equal_nan=True) for k in small)
