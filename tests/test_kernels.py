"""The grid kernels (the shared C++ core) on crafted grids: exact ranks vs brute force (ties, Inf, NaN, 0) at any threads and passes;
screening bounds hold the exact scores, at any team size; fixlog52 vs high precision; memory-mode ranks vs brute force on its keys,
at any number of passes. The core's own paths for huge grids are tested in hypercom-core (test-knob builds of its driver)."""
import decimal

import numpy as np
import pytest

from hypercom import _core
from hypercom import buckets
from hypercom import kernel_gpu
from hypercom import memory
from hypercom import memory_mode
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
        F = layout.blocks[layout.offsets[s]:layout.offsets[s] + m * m].reshape(m, m).T  # column-major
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


def fixlog52(x):
    """2^52 ln(x) of one double, by the core"""
    return int(memory_mode.fixlog_array(np.array([x], dtype=np.float64))[0])


def get48(buf, pos):
    v = 0
    for k in range(6):
        v |= int(buf[pos + k]) << (8 * k)
    return v


def tile_offset(i, j):
    """Byte offset in its block of entry (i, j) of a tile at or above the diagonal tiles (i // TILE <= j // TILE)"""
    I = i // memory_mode.TILE
    J = j // memory_mode.TILE
    return memory_mode.TILE_BYTES * (J * (J + 1) // 2 + I) + 6 * (memory_mode.TILE * (j % memory_mode.TILE) + i % memory_mode.TILE)


def tile_value(buf, t0, i, j):
    """Λ - base of entry (i, j) of the block whose tiles start at t0 (below the diagonal tiles: its mirror)"""
    if i // memory_mode.TILE > j // memory_mode.TILE:
        return get48(buf, int(t0) + tile_offset(j, i))
    return get48(buf, int(t0) + tile_offset(i, j))


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("passes", [1, 2])
def test_exact_kernel_vs_brute_force(seed, passes):
    layout, A, B = crafted_layout(seed, [40, 1, 23, 9], CHOICES)
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    sender, receiver = score.score_grids_cpu(layout, A, B, lig, rec, threads=3, passes=passes)
    for g in range(3):
        net = lig[g] < 0
        ws, wr = brute_force(layout, np.ones(layout.n) if net else A[:, lig[g]], np.ones(layout.n) if net else B[rec[g]], net)
        assert np.array_equal(sender[:, g], ws, equal_nan=True)
        assert np.array_equal(receiver[:, g], wr, equal_nan=True)


@pytest.mark.parametrize("keep_ids", [False, True])
def test_screen_bounds_hold(keep_ids):
    layout, A, B = crafted_layout(5, [60, 2, 31], CHOICES)
    lig = np.array([0, 1])
    rec = np.array([1, 0])
    sb = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3, keep_ids=keep_ids)
    screen_cpu.release()
    sender, receiver = score.score_grids_cpu(layout, A, B, lig, rec, threads=1)
    with np.errstate(invalid="ignore"):
        for lo, x, hi in [(sb["sender_lo"], sender, sb["sender_hi"]), (sb["receiver_lo"], receiver, sb["receiver_hi"])]:
            ok = ~np.isnan(x)
            assert np.all(lo[ok] <= x[ok] * (1 + 1e-15)) and np.all(x[ok] <= hi[ok] * (1 + 1e-15))


def test_fixlog52_vs_high_precision():
    rng = np.random.default_rng(7)
    xs = np.concatenate([np.exp(rng.uniform(-700, 700, 2000)), rng.random(2000), [5e-324, 2.2e-308, 1.0, 2.0, 1.7976931348623157e308]])
    decimal.getcontext().prec = 60
    for x in xs:
        want = decimal.Decimal(float(x)).ln() * (2 ** 52)
        got = fixlog52(float(x))
        assert abs(decimal.Decimal(int(got)) - want) <= 1, x
    assert fixlog52(1.0) == 0
    core = np.empty(len(xs), dtype=np.int64)
    _core.fixlog52(xs, core)
    assert np.array_equal(core, np.array([fixlog52(float(x)) for x in xs], dtype=np.int64))


def test_memory_mode_ranks_vs_keys(fixture_steps, memory_gb):
    """Memory mode ranks exactly by its integer keys, the same at any number of passes"""
    kern = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern)
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], layout, ["Thbs1", None], ["Sdc4", None])
    results = []
    for passes in [1, 2, 3, 5]:
        layout.passes = passes
        results.append(memory_mode.score_grids_lambda(layout, A, B, lig, rec, threads=2))
    for r in results[1:]:
        assert np.array_equal(r[0], results[0][0]) and np.array_equal(r[1], results[0][1])
    lam = layout.lam
    sh = 52 - lam.p
    for g in range(2):
        net = lig[g] < 0
        c1 = np.empty(layout.n, dtype=np.int64)
        c2 = np.empty(layout.n, dtype=np.int64)
        memory_mode.grid_keys(layout.row_sample, np.ones(layout.n) if net else A[:, lig[g]], np.ones(layout.n) if net else B[rec[g]], net,
                     sh, lam.base, lam.lD52, lam.kD, c1, c2)
        keys = []
        for s, m in enumerate(layout.sizes):
            st = layout.starts[s]
            K = np.array([[c1[st + i] + c2[st + j] + (-1 if net else 1) * tile_value(lam.bytes, lam.toff[s], i, j) for j in range(m)]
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
    assert nb == 0 and ncoarse == 0
    rng = np.random.default_rng(1)
    keys = rng.integers(1, 2 ** 63, 100000, dtype=np.uint64) | np.uint64(1 << 63)
    lo, cshift, mask, ncoarse, nb = buckets.make_buckets(keys, len(keys), cell_base, cell_shift)
    assert nb <= buckets.IDS_MAX


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_threads_and_passes_heavy_ties(threads):
    """The same scores and screening bounds at any threads and passes on grids with heavy ties (buckets above 2^12 entries), Inf,
    NaN, 0, tiny and huge values, and a sample of one cell"""
    for choices in (CHOICES[:5], CHOICES):
        layout, A, B = crafted_layout(11, [420, 1, 260, 37], choices)
        lig = np.array([0, 1, -1])
        rec = np.array([1, 0, -1])
        want = score.score_grids_cpu(layout, A, B, lig, rec, 1)
        for passes in [1, 3]:
            got = score.score_grids_cpu(layout, A, B, lig, rec, threads, passes)
            assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(want, got, strict=True))
        want_b = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=1)
        got_b = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=threads)
        assert all(np.array_equal(want_b[k], got_b[k], equal_nan=True) for k in want_b)


def test_rank_mean_empty_score_bits():
    # a score of no entries: x86's NaN on every CPU, as the core's rank_mean (arm64's 0 / 0 clears the sign)
    got = score.rank_mean(np.array([0, 3, 0, 2]), np.array([0, 2, 5, 0]), 4.0)
    assert [int(v) for v in got.view(np.uint64)] == [0xFFF8 << 48, 0x3FD8 << 48, 0, 0x7FF0 << 48]


needs_gpu = pytest.mark.skipif(not kernel_gpu.gpu_status()[0], reason="no GPU")


@needs_gpu
def test_gpu_exact_and_screen_vs_cpu():
    """The GPU's integer rank sums and screening bounds are the CPU's (ties, Inf, NaN, 0, tiny and huge values, a sample of one)"""
    layout, A, B = crafted_layout(13, [300, 1, 180, 37], CHOICES)
    lig = np.array([0, 1, -1])
    rec = np.array([1, 0, -1])
    cpu = score.score_grids_cpu(layout, A, B, lig, rec, 3)
    for method, permute in [("bucket", True), ("sort", True), ("sort", False)]:
        (rs, rc, cs, cc), K = kernel_gpu.rank_sums_gpu(layout, A, B, lig, rec, permute, method=method)
        denom = (K - 1).astype(np.float64)[:, None]
        assert np.array_equal(score.rank_mean(rs, rc, denom).T, cpu[0], equal_nan=True)
        assert np.array_equal(score.rank_mean(cs, cc, denom).T, cpu[1], equal_nan=True)
    sb_cpu = screen_cpu.screen_blocks(layout, A, B, lig[:2], rec[:2], threads=3)
    sb_gpu = kernel_gpu.screen_grids_gpu(layout, A, B, lig[:2], rec[:2], 3)
    assert all(np.array_equal(sb_cpu[k], sb_gpu[k], equal_nan=True) for k in sb_cpu)


@needs_gpu
def test_gpu_memory_mode_vs_cpu(fixture_steps, memory_gb):
    """Memory mode on the GPU gives the CPU's scores and bounds"""
    kern = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern)
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], layout, ["Thbs1", "Tgfb1", None], ["Sdc4", "Tgfbr1", None])
    cpu = memory_mode.score_grids_lambda(layout, A, B, lig, rec, 2)
    gpu = memory_mode.score_grids_lambda(layout, A, B, lig, rec, 2, "gpu")
    assert np.array_equal(cpu[0], gpu[0]) and np.array_equal(cpu[1], gpu[1])
    sb_cpu = memory_mode.screen_lambda(layout, A, B, lig[:2], rec[:2], 2)
    sb_gpu = memory_mode.screen_lambda(layout, A, B, lig[:2], rec[:2], 2, "gpu")
    assert all(np.array_equal(sb_cpu[k], sb_gpu[k], equal_nan=True) for k in sb_cpu)


@needs_gpu
def test_gpu_bucket_fallbacks():
    """Bucket ranking's other paths give the CPU's scores: a tie group of more than CAP1 entries in one bucket (cupy sort), crowded
    sub-buckets (CUB sort) and catch-all buckets wider than 64 - IDX_BITS key bits (1e-300 .. 1e300)"""
    rng = np.random.default_rng(5)
    sizes = np.array([150, 120])
    n = int(sizes.sum())
    layout = score.GridLayout(np.arange(n).astype(str), np.arange(n), np.repeat(np.arange(2), sizes), sizes)
    layout.blocks = np.full(layout.total, 2.0)
    pick = rng.random(layout.total)
    layout.blocks[pick < 0.3] = rng.choice([1.0, 1.0 + 2 ** -52, 1.0 + 2 ** -51, 4.0], size=int((pick < 0.3).sum()))
    layout.blocks[pick > 0.995] = rng.choice([1e-300, 1e300, 1e-200, 1e200], size=int((pick > 0.995).sum()))
    layout.order = np.arange(n)
    A = np.ones((n, 1))
    B = np.ones((1, n))
    lig, rec = np.array([0, -1]), np.array([0, -1])
    before = kernel_gpu.STATS["big_buckets"]
    cpu = score.score_grids_cpu(layout, A, B, lig, rec, 3)
    (rs, rc, cs, cc), K = kernel_gpu.rank_sums_gpu(layout, A, B, lig, rec, method="bucket")
    denom = (K - 1).astype(np.float64)[:, None]
    assert np.array_equal(score.rank_mean(rs, rc, denom).T, cpu[0], equal_nan=True)
    assert np.array_equal(score.rank_mean(cs, cc, denom).T, cpu[1], equal_nan=True)
    assert kernel_gpu.STATS["big_buckets"] > before


@needs_gpu
def test_gpu_count_overflow_recount():
    """A bucket of more than 65535 entries per CTA overflows the shared-memory counts: the grid is counted again (same bounds and
    scores as the CPU)"""
    import cupy as cp
    s = int(np.ceil(np.sqrt(kernel_gpu.count_grid() * 4 * 65536 * 1.3)))
    sizes = np.array([s])
    layout = score.GridLayout(np.arange(s).astype(str), np.arange(s), np.zeros(s, dtype=np.int64), sizes)
    layout.blocks = np.full(layout.total, 0.5)
    layout.blocks[::7] = 0.25
    layout.order = np.arange(s)
    A = np.ones((s, 1))
    B = np.ones((1, s))
    lig, rec = np.array([0]), np.array([0])
    before = kernel_gpu.STATS["recount"]
    sb_cpu = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=8)
    sb_gpu = kernel_gpu.screen_grids_gpu(layout, A, B, lig, rec, 8)
    assert all(np.array_equal(sb_cpu[k], sb_gpu[k], equal_nan=True) for k in sb_cpu)
    cpu = score.score_grids_cpu(layout, A, B, lig, rec, 8)
    gpu = kernel_gpu.score_grids_gpu(layout, A, B, lig, rec, 8)
    assert np.array_equal(cpu[0], gpu[0], equal_nan=True) and np.array_equal(cpu[1], gpu[1], equal_nan=True)
    assert kernel_gpu.STATS["recount"] >= before + 2
    del layout
    cp.get_default_memory_pool().free_all_blocks()


@needs_gpu
def test_gpu_integer_division():
    """The GPU keys' integer division is __ddiv_rn bit for bit: random normal doubles over the whole exponent range (fast path and its
    range fallback) and zeros, subnormals, Inf, NaN, negative values (FP64 fallback)"""
    import cupy as cp
    src = kernel_gpu.SOURCE + r"""
extern "C" __global__ void quot_check(const double *a, const double *b, const double *f, i64 n, unsigned long long *bad){
  const i64 t = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= n) return;
  const u64 want = (u64) __double_as_longlong(__ddiv_rn(__dmul_rn(a[t], b[t]), f[t]));
  if(quot_bits(a[t], b[t], f[t]) != want) atomicAdd(bad, 1ULL);
}
"""
    mod = cp.RawModule(code=src, options=kernel_gpu.nvrtc_options("-DINTDIV=1"))
    rng = np.random.default_rng(3)
    n = 1 << 22
    bits = rng.integers(0, 2 ** 63, size=(3, n), dtype=np.uint64) | (rng.integers(0, 2, size=(3, n), dtype=np.uint64) << np.uint64(63))
    vals = bits.view(np.float64).copy()
    special = np.array([0.0, -0.0, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, np.inf, -np.inf, np.nan, 1.0, -1.0,
                        1.0000000000000002, 0.9999999999999999, 1e-160, 1e160])
    for r in range(3):
        idx = rng.integers(0, n, size=n // 16)
        vals[r, idx] = rng.choice(special, size=len(idx))
    near = rng.lognormal(sigma=3.0, size=(3, n // 4))
    vals[:, :n // 4] = near
    a, b, f = (cp.asarray(v) for v in vals)
    bad = cp.zeros(1, dtype=cp.uint64)
    mod.get_function("quot_check")((n // 256,), (256,), (a, b, f, np.int64(n), bad))
    assert int(bad.get()[0]) == 0


@needs_gpu
def test_gpu_hist16_carry():
    """The sweep kernels' 16-bit shared counters (hist16_add) count exactly when a low-half wrap and high-half adds meet in one word:
    bucket 0 wraps once while 1023 threads add to bucket 1 at 65535 (one block per trial, some trials hit the window; the
    counts as screen_count flushes them)"""
    import cupy as cp
    from hypercom import kernel_sweep
    src = kernel_sweep.SOURCE + r"""
extern "C" __global__ void hist16_trials(unsigned init, int nlow, unsigned *cg){
  __shared__ unsigned hist[1];
  unsigned *c = cg + 2 * blockIdx.x;
  if(threadIdx.x == 0) hist[0] = init;
  __syncthreads();
  if((int) threadIdx.x < nlow) hist16_add(hist, c, 0);
  else hist16_add(hist, c, 1);
  __syncthreads();
  if(threadIdx.x == 0){
    atomicAdd(c, hist[0] & 0xFFFFu);
    atomicAdd(c + 1, hist[0] >> 16);
  }
}
"""
    fn = cp.RawModule(code=src, options=kernel_gpu.nvrtc_options("-DINTDIV=1")).get_function("hist16_trials")
    trials = 1000
    for init, nlow in [(0xFFFFFFFF, 1), (0xFFFEFFFF, 1), (0xFFFFFFFF, 64)]:
        cg = cp.zeros((trials, 2), dtype=cp.uint32)
        for t in range(trials):
            fn((1,), (1024,), (np.uint32(init), np.int32(nlow), cg[t]))
        want = [(init & 0xFFFF) + nlow, (init >> 16) + 1024 - nlow]
        got = cg.get()
        assert np.all(got[:, 0] == want[0]) and np.all(got[:, 1] == want[1]), (init, nlow)


@needs_gpu
def test_gpu_upload():
    """The chunked upload copies arrays exactly (sizes off the chunk, two dtypes)"""
    rng = np.random.default_rng(2)
    for size, dtype in [(kernel_gpu.UPLOAD_CHUNK // 8 * 3 + 17, np.float64), (12345, np.uint16), (1, np.float64)]:
        x = (rng.random(size) * 60000).astype(dtype)
        assert np.array_equal(kernel_gpu.upload(x).get(), x)


@needs_gpu
def test_gpu_lambda_vs_cpu(fixture_steps, memory_gb):
    """Lambda made on the GPU gives the CPU memory mode's scores and bounds bit for bit, on the GPU and (tiles copied back) on the CPU"""
    kern_cpu = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    kern_gpu = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    cpu_layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern_cpu)
    gpu_layout = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern_gpu, "gpu")
    assert gpu_layout.lam.gpu_words is not None and cpu_layout.lam.gpu_words is None
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], cpu_layout, ["Thbs1", "Tgfb1", None], ["Sdc4", "Tgfbr1", None])
    want = memory_mode.score_grids_lambda(cpu_layout, A, B, lig, rec, 2)
    for backend in ("gpu", "cpu"):
        got = memory_mode.score_grids_lambda(gpu_layout, A, B, lig, rec, 2, backend)
        assert np.array_equal(want[0], got[0], equal_nan=True) and np.array_equal(want[1], got[1], equal_nan=True)
    sb_cpu = memory_mode.screen_lambda(cpu_layout, A, B, lig[:2], rec[:2], 2)
    for backend in ("gpu", "cpu"):
        sb = memory_mode.screen_lambda(gpu_layout, A, B, lig[:2], rec[:2], 2, backend)
        assert all(np.array_equal(sb_cpu[k], sb[k], equal_nan=True) for k in sb_cpu)


@needs_gpu
def test_gpu_blocks_vs_cpu(fixture_steps):
    """F's within-sample blocks made on the GPU from the factors are the core's bit for bit (and the host copy made on demand too)"""
    cpu = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2)
    gpu = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, None, "gpu")
    assert gpu.gpu_blocks is not None and gpu._blocks is None
    assert np.array_equal(gpu.gpu_blocks.get(), cpu.blocks)
    assert np.array_equal(gpu.blocks, cpu.blocks)


@needs_gpu
def test_gpu_build_falls_back(fixture_steps, memory_gb, monkeypatch):
    """Without room on the card, the blocks and memory mode's tiles are made on the host (as for the CPU) and the scores are the same"""
    cpu = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2)
    monkeypatch.setattr(kernel_gpu, "gpu_budget", lambda: 1 << 20)
    gpu = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, None, "gpu")
    assert gpu.gpu_blocks is None and np.array_equal(gpu.blocks, cpu.blocks)
    kern = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    mem = score.make_layout(fixture_steps["inf_mat"], fixture_steps["metadata"], 2, kern, "gpu")
    assert mem.lam.gpu_words is None
    A, B, lig, rec = score.grid_inputs(fixture_steps["inf_mat"], gpu, ["Thbs1", None], ["Sdc4", None])
    want = score.score_grids_cpu(cpu, A, B, lig, rec, 2)
    got = kernel_gpu.score_grids_gpu(gpu, A, B, lig, rec, 2)
    assert np.array_equal(want[0], got[0], equal_nan=True) and np.array_equal(want[1], got[1], equal_nan=True)


def test_pool_limit():
    """CuPy's pool takes 90 % of a large card and leaves at least 3 GiB of a small one"""
    GiB = 2 ** 30
    for total, want in [(16303 << 20, (16303 << 20) - 3 * GiB), (143771 << 20, int(0.9 * (143771 << 20))), (24 * GiB, 21 * GiB)]:
        assert kernel_gpu.pool_limit(total) == want


def test_memory_mode_on_gpu(fixture_steps, monkeypatch):
    """On the GPU memory mode is chosen when exact mode's F blocks do not fit on the card beside the sweeps' work and the factors still
    to come, whether its tiles fit or not; never on the CPU, never when F fits, and not with HYPERCOM_GPU_MEMORY_MODE=0"""
    from hypercom import kernel_sweep
    inf_mat, meta = fixture_steps["inf_mat"], fixture_steps["metadata"]
    samples = meta["sample"].astype(object)
    sizes = samples[samples != "gene"].value_counts().to_numpy().astype(np.int64)
    tiles = -(-sizes // 8)
    f_bytes = 8 * int((sizes ** 2).sum())
    lam_bytes = 384 * int((tiles * (tiles + 1) // 2).sum())
    assert lam_bytes < f_bytes
    monkeypatch.setattr(inf_mat, "_gpu_factors", None, raising=False)
    held = kernel_gpu.factor_bytes(inf_mat)
    assert held > 8 * len(inf_mat.nodes)
    work = kernel_sweep.work_bytes(sizes) + held
    for budget, backend, want in [(lam_bytes, "gpu", "memory"), (lam_bytes, "auto", "memory"), (lam_bytes, "cpu", "exact"),
                                  (f_bytes, "gpu", "exact"), (f_bytes - 1, "gpu", "memory"), (lam_bytes - 1, "gpu", "memory")]:
        monkeypatch.setattr(kernel_gpu, "gpu_budget", lambda b=budget: b + work)
        assert memory.choose_kernel(inf_mat, meta, None, False, backend).type == want
    monkeypatch.setattr(kernel_gpu, "gpu_budget", lambda: f_bytes + work - held)
    assert memory.choose_kernel(inf_mat, meta, None, False, "gpu").type == "memory"
    monkeypatch.setattr(kernel_gpu, "gpu_budget", lambda: lam_bytes + work)
    monkeypatch.setenv("HYPERCOM_GPU_MEMORY_MODE", "0")
    assert memory.choose_kernel(inf_mat, meta, None, False, "gpu").type == "exact"


@needs_gpu
@pytest.mark.parametrize("host, chunk, pool", [("0", 0, 0), ("1", 0, 0), ("1p", 0, 0), ("1", 1 << 16, 1 << 14)])
def test_gpu_sweep_vs_cpu(fixture_steps, memory_gb, monkeypatch, host, chunk, pool):
    """The sweep kernels (kernel_sweep: chunks on the GPU, bucket ranking; or in pinned or ordinary host memory, memory mode's
    fine-bucket passes; small chunks, a small pool so grids take several ranking passes) give the CPU's scores and screening bounds
    bit for bit, exact and memory mode"""
    from hypercom import kernel_sweep
    from hypercom import screen
    inf_mat, meta = fixture_steps["inf_mat"], fixture_steps["metadata"]
    ligs, recs = ["Thbs1", "Tgfb1", "Tgfb1"], ["Sdc4", "Tgfbr1", "Tgfbr2"]
    for mem in (None, memory_gb):
        monkeypatch.setattr(kernel_sweep, "_SWEEP", False)
        lay_cpu = score.make_layout(inf_mat, meta, 2, memory.choose_kernel(inf_mat, meta, mem), "cpu")
        want = score.score_grids(inf_mat, lay_cpu, ligs + [None], recs + [None], 2, "cpu")
        want_b = screen.screen_grids(inf_mat, lay_cpu, ligs, recs, 2, "cpu")
        monkeypatch.setattr(kernel_sweep, "_SWEEP", True)
        monkeypatch.setattr(kernel_sweep, "_HOST", host != "0")
        monkeypatch.setattr(kernel_sweep, "_PAGEABLE", host == "1p")
        monkeypatch.setattr(kernel_sweep, "CHUNK_BYTES", chunk or kernel_sweep.CHUNK_BYTES)
        monkeypatch.setattr(kernel_sweep, "_POOL", pool)
        lay = score.make_layout(inf_mat, meta, 2, memory.choose_kernel(inf_mat, meta, mem), "gpu")
        got = score.score_grids(inf_mat, lay, ligs + [None], recs + [None], 2, "gpu")
        got_b = screen.screen_grids(inf_mat, lay, ligs, recs, 2, "gpu")
        assert lay.sweep is not None and lay.sweep.resident == (host == "0") and lay.sweep.pinned == (host == "1")
        assert np.array_equal(want[0], got[0], equal_nan=True) and np.array_equal(want[1], got[1], equal_nan=True)
        assert all(np.array_equal(want_b[k], got_b[k], equal_nan=True) for k in want_b)


@needs_gpu
def test_gpu_store_room(fixture_steps, memory_gb, monkeypatch):
    """The sweep store stays on the GPU only with work_bytes of room beside it (screening's and ranking's buffers), else it is kept in
    host memory"""
    from hypercom import kernel_sweep
    inf_mat, meta = fixture_steps["inf_mat"], fixture_steps["metadata"]
    monkeypatch.setattr(kernel_sweep, "_SWEEP", True)
    for mem in (None, memory_gb):
        kern = memory.choose_kernel(inf_mat, meta, mem)
        lay = score.make_layout(inf_mat, meta, 2, kern, "gpu")
        nbytes = kernel_sweep.store_of(lay).nbytes + kernel_sweep.work_bytes(lay.sizes)
        for budget, want in [(nbytes, True), (nbytes - 1, False)]:
            monkeypatch.setattr(kernel_gpu, "gpu_budget", lambda b=budget: b)
            lay = score.make_layout(inf_mat, meta, 2, kern, "gpu")
            assert kernel_sweep.store_of(lay).resident == want
        monkeypatch.undo()
        monkeypatch.setattr(kernel_sweep, "_SWEEP", True)


@needs_gpu
@pytest.mark.parametrize("where", ["screen_batch", "rank_buckets"])
def test_gpu_out_of_memory_moves_store(fixture_steps, memory_gb, monkeypatch, where):
    """When the GPU runs out of memory beside the store, the store moves to host memory and the batch runs again: scores and bounds the
    CPU's bit for bit; with the store already in host memory, it stops with OUT_OF_MEMORY"""
    from hypercom import kernel_sweep
    from hypercom import screen
    inf_mat, meta = fixture_steps["inf_mat"], fixture_steps["metadata"]
    ligs, recs = ["Thbs1", "Tgfb1", "Tgfb1"], ["Sdc4", "Tgfbr1", "Tgfbr2"]
    real = getattr(kernel_sweep, where)
    for mem in (None, memory_gb):
        # a fresh Kernel per layout: memory mode keeps the tiles of the layout it first made (CPU tiles take no sweeps)
        lay_cpu = score.make_layout(inf_mat, meta, 2, memory.choose_kernel(inf_mat, meta, mem), "cpu")
        want = score.score_grids(inf_mat, lay_cpu, ligs + [None], recs + [None], 2, "cpu")
        want_b = screen.screen_grids(inf_mat, lay_cpu, ligs, recs, 2, "cpu")
        monkeypatch.setattr(kernel_sweep, "_SWEEP", True)
        calls = []

        def once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise kernel_gpu.cp.cuda.memory.OutOfMemoryError(1 << 40, 0, 0)
            return real(*args, **kwargs)

        monkeypatch.setattr(kernel_sweep, where, once)
        lay = score.make_layout(inf_mat, meta, 2, memory.choose_kernel(inf_mat, meta, mem), "gpu")
        got = score.score_grids(inf_mat, lay, ligs + [None], recs + [None], 2, "gpu")
        got_b = screen.screen_grids(inf_mat, lay, ligs, recs, 2, "gpu")
        assert len(calls) >= 1 and not lay.sweep.resident
        assert np.array_equal(want[0], got[0], equal_nan=True) and np.array_equal(want[1], got[1], equal_nan=True)
        assert all(np.array_equal(want_b[k], got_b[k], equal_nan=True) for k in want_b)

        def oom(*args, **kwargs):
            raise kernel_gpu.cp.cuda.memory.OutOfMemoryError(1, 0, 0)

        monkeypatch.setattr(kernel_sweep, "_HOST", True)
        monkeypatch.setattr(kernel_sweep, "screen_batch", oom)
        lay = score.make_layout(inf_mat, meta, 2, memory.choose_kernel(inf_mat, meta, mem), "gpu")
        with pytest.raises(MemoryError, match="too little free memory"):
            screen.screen_grids(inf_mat, lay, ligs, recs, 2, "gpu")
        monkeypatch.undo()


def test_memory_passes(fixture_steps, memory_gb):
    """Memory mode always ranks in 3 passes, as R, and needs R's memory estimate"""
    kern = memory.choose_kernel(fixture_steps["inf_mat"], fixture_steps["metadata"], memory_gb)
    assert kern.type == "memory" and kern.passes == memory.MEMORY_PASSES == 3
    sizes = fixture_steps["metadata"]["sample"].astype(object)
    K = memory.cell_pairs(sizes[sizes != "gene"].value_counts().to_numpy())
    assert kern.need == memory.kernel_memory(K)["memory"]


def test_screen_team_sizes(monkeypatch):
    """Bounds equal at any team size (one team per thread, or all threads in one team on one grid), also when unsampled keys lie 1
    below the sampled minimum, below 2^63 (negative Q)"""
    for craft in [False, True]:
        layout, A, B = crafted_layout(14, [400, 2, 120], CHOICES)
        if craft:
            layout.blocks[:] = -1.0
            s = 400
            F0 = layout.blocks[:s * s].reshape(s, s).T  # column-major: F0[i, j]
            F0[1::2, :] = np.nextafter(-1.0, 0.0)
            A[:] = 1.0
            B[:] = 1.0
            assert buckets.sample_step(layout.total) == 2
        lig = np.array([0, 1])
        rec = np.array([1, 0])
        monkeypatch.setattr(screen_cpu, "id_budget", lambda entries, tiles: float(1 << 40))
        apart = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3)
        monkeypatch.setattr(screen_cpu, "id_budget", lambda entries, tiles: 1.0)
        together = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=3)
        assert all(np.array_equal(apart[k], together[k], equal_nan=True) for k in apart)


def test_screen_kept_ids_from_threads():
    """Screening with kept bucket ids from two Python threads at once, and releasing them from a third, gives the bounds of one call"""
    from concurrent.futures import ThreadPoolExecutor
    layout, A, B = crafted_layout(15, [300, 2, 150], CHOICES)
    lig = np.array([0, 1])
    rec = np.array([1, 0])
    want = screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=2)

    def screen(k):
        if k % 3 == 2:
            screen_cpu.release()
            return None
        return screen_cpu.screen_blocks(layout, A, B, lig, rec, threads=2, keep_ids=True)
    with ThreadPoolExecutor(3) as pool:
        got = [x for x in pool.map(screen, range(24)) if x is not None]
    screen_cpu.release()
    for sb in got:
        assert all(np.array_equal(want[k], sb[k], equal_nan=True) for k in want)
