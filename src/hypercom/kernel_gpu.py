"""Grid kernels on an NVIDIA GPU (CuPy): exact ranks, memory-mode ranks and screening bounds, the same integer sums as the CPU
kernels, so the same scores and bounds bit for bit

Exact scoring and memory mode (score_grids_gpu), per grid:
1. Keys: each entry's order-preserving uint64 key (0 if skipped) into one array: from Q = (a b) / F of the influence blocks, with
   IEEE round-to-nearest multiply and divide (no fused multiply-add), or in memory mode from Λ's tiles and the per-cell key parts
   (memory_mode.grid_keys, made on the CPU).
2. Sort: the keys sorted in place with the permutation (thrust's stable sort by key); the skipped (0) come first, z of them.
3. Rank and sum: each sorted key's min rank - 1 is the start of its run of equal keys minus z, added to its entry's row and column
   sums with integer atomics (any order gives the same sums; the counts come from step 1).
When the permutation does not fit (PERMUTE_BYTES per entry), the keys are sorted alone and step 3 is a pass over tiles of TR rows x
TC columns (sums and counts added up per row by each warp and per column by each thread, then atomics): each entry's key is made again and its min rank - 1 is its lower bound in the sorted keys minus z, found through fences (every
FENCE-th sorted key, held in the L2 cache; a table over the top CELL_BITS bits of the key range gives the fences to search) and a
window of FENCE keys.
Only the integer sums come back; scores are divided on the CPU (score.rank_mean). Memory on the GPU: the influence blocks (8 B
per entry) or Λ's tiles (3 B), the keys and permutation with the sort's buffers (PERMUTE_BYTES), or the keys and the
sort's buffer (SEARCH_BYTES).

Screening (screen_grids_gpu): R's bucket table from R's key sample (gathered on the GPU, made on the CPU by buckets.make_buckets),
each bucket's entries counted with atomics, then each entry's bound sums as screen_cpu adds them; bounds divided on the CPU.

The influence blocks or tiles are uploaded once per layout. Grids that do not fit on the GPU (CuPy's pool, pool_limit of the card) are
scored on the CPU, with a message.
"""
import os

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

from hypercom import buckets
from hypercom import score
from hypercom import screen_cpu

MEMORY_FRACTION = 0.9
MIN_LEFT = 3 << 30
TR = 256
TC = 32
FENCE = 64
SEARCH_BYTES = 17
PERMUTE_BYTES = 33
CELL_BITS = 20
SCREEN_BATCH = 8
STATS = {"recount": 0, "big_buckets": 0}
ISSUES = "https://github.com/pawelab/HyperCom-py/issues"
OUT_OF_MEMORY = ("the GPU has too little free memory for these grids; run with backend='cpu', or with a smaller memory_gb (memory mode "
                 "needs less), or split the cells into more samples (this changes the results: cells are compared only within their "
                 "sample)")
PT = 256
PCOLS = 8
PCAP = PT * PCOLS
SCREEN_BYTES = 3
BUCKET_BYTES = 25

CUDA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda")


def internal_error(what):
    """The error of an unexpected state in the GPU kernels (what: a few words), for users to report"""
    return RuntimeError(f"internal error in the GPU kernels ({what}); please report at {ISSUES}, or run with backend='cpu'")


def read_cuda(name):
    """A CUDA source vendored from hypercom-core (include/hypercom/gpu, with keys.h; hypercom-core's tools/vendor.py --gpu), ending in a
    comment with the MD5 of the headers it includes: CuPy's kernel cache is keyed on the source text alone, so a changed header then
    compiles again instead of loading a stale kernel"""
    import hashlib
    with open(os.path.join(CUDA_DIR, "hypercom", "gpu", name), encoding="utf-8") as fh:
        source = fh.read()
    digest = hashlib.md5()
    for header in (("keys.h",), ("gpu", "common.cuh")):
        with open(os.path.join(CUDA_DIR, "hypercom", *header), "rb") as fh:
            digest.update(fh.read())

    return source + f"\n// included headers {digest.hexdigest()}\n"


def card_fits(need, margin=64 << 20):
    """Whether need bytes and a margin fit in what the GPU can still give (gpu_budget)"""
    return need + margin <= gpu_budget()


SOURCE = read_cuda("grid.cuh")


RANK_SOURCE = read_cuda("rank.cuh")
CAP0 = 256 * 16
CAP1 = 512 * 16
_rank_module = None


def rank_module():
    """The CUB block-sort kernels of bucket ranking, compiled with CuPy's CCCL headers, and their shared memory bytes"""
    global _rank_module
    if _rank_module is None:
        inc = os.path.join(os.path.dirname(cp.__file__), "_core", "include", "cupy", "_cccl")
        mod = cp.RawModule(code=RANK_SOURCE, options=("--std=c++17", "-I" + os.path.join(inc, "cub"), "-I" + os.path.join(inc, "libcudacxx"),
                                                      "-I" + inc, "-I" + CUDA_DIR))
        sz = cp.zeros(2, dtype=cp.uint32)
        mod.get_function("smem_bytes")((1,), (1,), (sz,))
        sz = [int(x) for x in sz.get()]
        for name, b in (("rank_buckets0", sz[0]), ("rank_buckets1", sz[1])):
            mod.get_function(name).max_dynamic_shared_size_bytes = b
        _rank_module = (mod, sz)
    return _rank_module

BUCKETS = 65536
SMEM_STEP = 32 << 10
_device = {}


def device():
    """The card's compute capability (major x 10 + minor), multiprocessors, L2 bytes, the shared memory a block may opt in to and its
    FP32 to FP64 speed ratio"""
    if not _device:
        d = cp.cuda.Device()
        a = d.attributes
        _device.update(cc=int(d.compute_capability), sms=a["MultiProcessorCount"], l2=a.get("L2CacheSize", 0),
                       smem=a["MaxSharedMemoryPerBlockOptin"], fp64=a.get("SingleToDoublePrecisionPerfRatio", 64))
    return _device


FP64_FAST = 4


def div_option():
    """The keys' division: the GPU's own (-DINTDIV=0) on cards with FP64 at least 1/FP64_FAST of FP32 (data-centre cards), integer
    division otherwise (where it is faster); the same bits either way"""
    return "-DINTDIV=0" if device()["fp64"] <= FP64_FAST else "-DINTDIV=1"


def table_bytes(full):
    """Bytes of a shared-memory bucket table: whole 32 KB steps of a block's shared memory, at most full (every bucket)"""
    return min(full, device()["smem"] // SMEM_STEP * SMEM_STEP)


def nvrtc_options(*extra):
    """NVRTC options of the grid kernels: C++17, the vendored headers (keys.h) on the include path, the buckets of the shared-memory
    tables (16-bit counters in pairs: count_smem, screen_count; 32-bit counters: screen_count32)"""
    tables = (f"-DSMEM_B={table_bytes(2 * BUCKETS) // 2}", f"-DSMEM_B32={table_bytes(4 * BUCKETS) // 4}")
    return ("--std=c++17", "-I" + CUDA_DIR, *tables, *extra)


_module = None


def module():
    global _module
    if _module is None:
        _module = cp.RawModule(code=SOURCE, options=nvrtc_options(div_option()))
    return _module


INSTALL = "pip install \"cupy-cuda12x[ctk]\""
PROBE = ("#include <cupy/complex.cuh>\n#include \"hypercom/keys.h\"\n"
         "extern \"C\" __global__ void hc_probe(int *x) { x[0] = 1; }\n")
_status: list = []


def first_line(e):
    """An exception's type and the first line of its text"""
    text = str(e).strip().splitlines()
    return type(e).__name__ + (": " + text[0] if text else "")


def check_gpu():
    """(True, "") when the GPU backend can run, else (False, what is missing): CuPy, a CUDA GPU of compute capability 8.0 or newer
    (the kernels' shared memory needs 96 KB a block), and NVIDIA's compiler (NVRTC) with the CUDA headers, as the kernels are built at
    run time (a tiny kernel that includes a CuPy header and a HyperCom one compiled to check: without a CUDA toolkit or the pip
    packages of cupy-cuda12x[ctk], CuPy runs but cannot compile; under Windows NVRTC cannot open a header whose folder path has a
    non-ASCII letter, so CuPy's own kernels and HyperCom's then fail, found 2026-12-06)"""
    if cp is None:
        return False, f"CuPy is not installed ({INSTALL})"
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return False, "CuPy finds no GPU"
        cc = device()["cc"]
    except Exception as e:
        return False, f"CuPy finds no CUDA GPU or driver ({first_line(e)})"
    if cc < 80:
        return False, f"the GPU's compute capability is {cc // 10}.{cc % 10}; the kernels need 8.0 or newer (RTX 30 series, A100 or newer)"
    try:
        cp.RawKernel(PROBE, "hc_probe", options=("--std=c++17", "-I" + CUDA_DIR)).compile()
    except Exception as e:
        folders = [d for d in (os.path.dirname(cp.__file__), CUDA_DIR) if not d.isascii()]
        if folders and "cannot open source file" in str(e):
            return False, (f"NVIDIA's compiler cannot open the GPU kernels' header files in {folders[0]}: it cannot read a folder path "
                           "with letters beyond plain ASCII (accents, umlauts, other alphabets); move the Python environment to a "
                           "folder whose path has only plain letters, such as C:\\envs")
        return False, (f"CuPy cannot compile the GPU kernels ({first_line(e)}); without a CUDA toolkit, {INSTALL} adds NVIDIA's compiler "
                       "and headers")

    return True, ""


def gpu_status():
    """check_gpu's answer, checked once per process"""
    if not _status:
        _status.append(check_gpu())
    return _status[0]


def memory_mode_on_gpu(sizes, held=0):
    """Whether exact mode's F blocks do not fit on the GPU (as kernel_sweep.Store keeps them, beside held bytes still to come,
    factor_bytes): exact mode then streams F from host memory for every pass, memory mode streams Λ, a third of F's bytes, or scores
    from the card when its tiles fit, about 1.8 times faster streamed and 2.5 on the card (desktop 57k / 60k, 2026-12-03; order,
    p-values and calls the same). HYPERCOM_GPU_MEMORY_MODE=0 keeps exact mode"""
    if os.environ.get("HYPERCOM_GPU_MEMORY_MODE", "") == "0":
        return False
    from hypercom import kernel_sweep
    sizes = np.asarray(sizes, dtype=np.int64)
    f_bytes = 8 * int((sizes ** 2).sum())

    return f_bytes > gpu_budget() - held - kernel_sweep.work_bytes(sizes)


def factor_bytes(inf_mat):
    """GPU bytes gpu_factors will keep for a factored influence matrix (0 once they are on the GPU): Store's check sees them in the
    pool, so memory_mode_on_gpu counts them too"""
    if getattr(inf_mat, "_gpu_factors", None) is not None:
        return 0
    N = len(inf_mat.nodes)
    nnz = len(inf_mat.hi)

    return 8 * int(np.size(inf_mat.Zt)) + 8 * (N + 1) + 12 * nnz + 8 * (int(np.size(inf_mat.rs)) + int(np.size(inf_mat.delta)))


def gpu_budget():
    """Bytes the GPU can still give this process: its free memory and the free blocks of CuPy's pool, within the pool's limit
    (pool_limit) less what the pool already holds in use"""
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    limit = pool_limit(total)
    pool.set_limit(size=limit)

    return int(min(free + pool.free_bytes(), limit - pool.used_bytes()))


def fresh_room():
    """Bytes CuPy's pool can still take from the card for new chunks, within its limit (pool_limit): unlike gpu_budget, its own
    free blocks do not count, as a large array cannot use the free ends of chunks in use"""
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    limit = pool_limit(total)
    pool.set_limit(size=limit)

    return int(min(free, limit - pool.total_bytes()))


def pool_limit(total):
    """CuPy's pool limit on a card of total bytes: MEMORY_FRACTION of it, leaving at least MIN_LEFT outside the pool (CUDA context,
    libraries, a display): 12.9 of a 16 GB card's 15.9 GiB, 126 of an H200's 140 GiB, where 0.8 left 28"""
    return int(min(MEMORY_FRACTION * total, total - MIN_LEFT))


UPLOAD_CHUNK = 32 << 20


def upload(x):
    """A host array copied to the GPU in chunks through two pinned buffers of UPLOAD_CHUNK bytes, each reused once its copy has
    finished (cp.asarray stages the whole array in pinned memory, which CuPy's pinned pool then keeps: as much host memory again as
    the array)"""
    import cupyx
    x = np.ascontiguousarray(x)
    out = cp.empty(x.shape, dtype=x.dtype)
    flat_in = x.reshape(-1)
    flat_out = out.reshape(-1)
    step = max(1, UPLOAD_CHUNK // x.dtype.itemsize)
    stage = [cupyx.empty_pinned(min(step, flat_in.size), dtype=x.dtype) for _ in range(2)]
    done = [None, None]
    for c, i in enumerate(range(0, flat_in.size, step)):
        j = min(i + step, flat_in.size)
        b = c % 2
        if done[b] is not None:
            done[b].synchronize()
        np.copyto(stage[b][:j - i], flat_in[i:j])
        flat_out[i:j].set(stage[b][:j - i])
        done[b] = cp.cuda.Event()
        done[b].record()
    cp.cuda.Device().synchronize()
    del stage
    cp.get_default_pinned_memory_pool().free_all_blocks()
    return out


def gpu_factors(inf_mat):
    """The factors of a factored influence matrix on the GPU, kept on it: the incidence by node (hyperedges ascending, as the core's
    node_incidence), Y = H / Delta in that order, Z hyperedge-major (Zen[e N + node]), r (1 - r), rs, delta"""
    import scipy.sparse
    f = getattr(inf_mat, "_gpu_factors", None)
    if f is not None:
        return f
    N = len(inf_mat.nodes)
    E = len(inf_mat.hp) - 1
    H = scipy.sparse.csc_matrix((np.asarray(inf_mat.hx, dtype=np.float64), np.asarray(inf_mat.hi), np.asarray(inf_mat.hp)), shape=(N, E))
    H = H.tocsr()
    H.sort_indices()
    ny = H.data / np.repeat(np.asarray(inf_mat.delta, dtype=np.float64), np.diff(H.indptr))
    Zt = upload(np.asarray(inf_mat.Zt, dtype=np.float64))
    Zen = cp.ascontiguousarray(Zt.T)
    del Zt
    c = 1.0 - float(inf_mat.r)
    f = {"nptr": cp.asarray(H.indptr.astype(np.int64)), "nedge": cp.asarray(H.indices.astype(np.int32)), "ny": cp.asarray(ny), "Zen": Zen,
         "N": N, "r": float(inf_mat.r), "rc": float(inf_mat.r) * c, "rs": cp.asarray(np.asarray(inf_mat.rs, dtype=np.float64)),
         "delta": cp.asarray(np.asarray(inf_mat.delta, dtype=np.float64))}
    inf_mat._gpu_factors = f
    return f


def blocks_gpu(inf_mat, layout):
    """The exact kernels' within-sample blocks of F made on the GPU from the factors (fill_blocks: the core's fill_block entry for
    entry), column-major per block as layout.blocks; the host holds none"""
    f = gpu_factors(inf_mat)
    out = cp.empty(layout.total, dtype=cp.float64)
    cell = np.ascontiguousarray(layout.node_idx, dtype=np.int32)
    fn = module().get_function("fill_blocks")
    for b, s in enumerate(layout.sizes.tolist()):
        if s == 0:
            continue
        st, off = int(layout.starts[b]), int(layout.offsets[b])
        cell_b = cp.asarray(cell[st:st + s])
        fn((-(-s // 32), -(-s // 32)), (256,), (cell_b, np.int64(s), f["nptr"], f["nedge"], f["ny"], f["Zen"], np.int64(f["N"]), f["rs"],
                                                 f["delta"], np.float64(f["r"]), np.float64(f["rc"]), out[off:off + s * s]))
    return out


class GpuLayout:
    """A layout's arrays on the GPU: the influence blocks or Λ's tiles (as uint16 words), block sizes, starts and offsets, and the
    tiles of TR x TC entries the kernels take"""

    def __init__(self, layout):
        self.mode = 0 if layout.lam is None else 1
        if self.mode == 0:
            self.F = layout.gpu_blocks if layout.gpu_blocks is not None else upload(layout.blocks)
        else:
            self.F = cp.zeros(1)
        if self.mode == 1:
            if layout.lam.gpu_words is not None:
                self.lam = layout.lam.gpu_words
            else:
                self.lam = upload(layout.lam.bytes.view(np.uint16))
            self.toff = cp.asarray(layout.lam.toff.astype(np.int64))
        else:
            self.lam = cp.zeros(1, dtype=cp.uint16)
            self.toff = cp.zeros(1, dtype=cp.int64)
        self.sizes = cp.asarray(layout.sizes)
        self.starts = cp.asarray(layout.starts)
        self.offsets = cp.asarray(layout.offsets)
        tb, tr0, tc0 = [], [], []
        for blk, s in enumerate(layout.sizes.tolist()):
            r = np.arange(0, s, TR)
            c = np.arange(0, s, TC)
            tb.append(np.full(len(r) * len(c), blk))
            tr0.append(np.repeat(r, len(c)))
            tc0.append(np.tile(c, len(r)))
        self.tb = cp.asarray(np.concatenate(tb).astype(np.int64))
        self.tr0 = cp.asarray(np.concatenate(tr0).astype(np.int64))
        self.tc0 = cp.asarray(np.concatenate(tc0).astype(np.int64))
        self.ntiles = int(self.tb.size)
        self.sfirst = None

    def tiles(self):
        return (self.tb, self.tr0, self.tc0, self.sizes, self.starts, self.offsets)


def gpu_layout(layout):
    if layout.gpu is None:
        layout.gpu = GpuLayout(layout)
    return layout.gpu


def key_args(g, a, b, net, c1, c2, sgn):
    none_f = cp.zeros(1)
    none_i = cp.zeros(1, dtype=cp.int64)
    return (np.int32(g.mode), g.F, g.lam, g.toff, a if a is not None else none_f, b if b is not None else none_f, np.int32(net),
            c1 if c1 is not None else none_i, c2 if c2 is not None else none_i, np.int64(sgn))


def grid_key_args(layout, g, A, B, lig, rec, key_parts=None):
    """kargs(k): the key arguments of grid k (key_args): its column of A and row of B on the GPU (ones for the network grid, lig[k]
    < 0), or in memory mode its per-cell key parts from key_parts(net, a, b) (memory_mode.grid_keys) and the sign"""
    n = layout.n
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)
    At_gpu = cp.asarray(At)
    Bc_gpu = cp.asarray(Bc)
    ones = cp.ones(n)

    def kargs(k):
        net = bool(lig[k] < 0)
        if layout.lam is None:
            return key_args(g, ones if net else At_gpu[lig[k]], ones if net else Bc_gpu[rec[k]], net, None, None, 1)
        c1, c2 = key_parts(net, np.ones(n) if net else At[lig[k]], np.ones(n) if net else Bc[rec[k]])
        return key_args(g, None, None, False, cp.asarray(c1), cp.asarray(c2), -1 if net else 1)

    return kargs


def cpu_fallback(layout, need, what):
    """Say (when the run is verbose) that a layout's grids need more GPU memory than is free, so they are what ("scored",
    "screened") on the CPU"""
    if layout.verbose:
        print(f"  grids of {layout.total} entries need ~{need / 2**30:.1f} GiB on the GPU, more than available: {what} on the CPU")


def resident_bytes(layout):
    return layout.total * 8 if layout.lam is None else layout.lam.size


def permutation_sort(keys):
    """Sort keys in place and return the permutation (uint64: the position each sorted key came from), by the thrust argsort CuPy
    builds on (a stable sort by key of the positions, which sorts the keys in place); None if this CuPy has no such entry point"""
    try:
        from cupy.cuda import thrust
        idx = cp.empty(keys.size, dtype=cp.uint64)
        thrust.argsort(keys.dtype, idx.data.ptr, keys.data.ptr, 0, [keys.size])
    except (ImportError, AttributeError, TypeError):
        return None
    return idx


def rank_grid_gpu(layout, g, ka, permute=True):
    """Integer rank sums and counts of one grid on the GPU (NumPy arrays: row sums, row counts, column sums, column counts) and K"""
    mod = module()
    total = layout.total
    n = layout.n
    keys = cp.empty(total, dtype=cp.uint64)
    if permute:
        out = cp.zeros((4, n), dtype=cp.uint64)
        mod.get_function("write_keys_counts")((g.ntiles,), (TR,), ka + g.tiles() + (keys, out[1], out[3]))
        idx = permutation_sort(keys)
        if idx is not None:
            z = int(cp.searchsorted(keys, cp.asarray([1], dtype=cp.uint64), side="left")[0])
            mod.get_function("sorted_sums")((-(-total // 256),), (256,), (keys, idx, np.int64(total), np.int64(z), g.sizes, g.starts,
                                                                         g.offsets, np.int64(len(layout.sizes)), out[0], out[2]))
            sums = out.get().astype(np.int64)
            del keys, idx, out
            return sums[0], sums[1], sums[2], sums[3], total - z
    mod.get_function("write_keys")((g.ntiles,), (TR,), ka + g.tiles() + (keys,))
    keys.sort()
    z = int(cp.searchsorted(keys, cp.asarray([1], dtype=cp.uint64), side="left")[0])
    nf = -(-total // FENCE)
    fences = cp.empty(nf, dtype=cp.uint64)
    mod.get_function("take_fences")((-(-nf // 256),), (256,), (keys, np.int64(total), np.int64(nf), np.int64(FENCE), fences))
    out = cp.zeros((4, n), dtype=cp.uint64)
    if z < total:
        kmin, kmax = (int(x) for x in keys[[z, total - 1]].get())
        sh = max(0, (kmax - kmin).bit_length() - CELL_BITS)
        ncell = ((kmax - kmin) >> sh) + 1
        cell = cp.empty(ncell + 1, dtype=cp.int64)
        mod.get_function("index_cells")((-(-(ncell + 1) // 256),), (256,), (fences, np.int64(nf), np.uint64(kmin), np.int64(sh),
                                                                           np.int64(ncell), cell))
        mod.get_function("rank_sums")((g.ntiles,), (TR,), ka + g.tiles() + (keys, np.int64(total), fences, np.int64(nf), np.int64(FENCE),
                                                                           np.int64(z), np.uint64(kmin), np.int64(sh), cell, out[0],
                                                                           out[1], out[2], out[3]))
        del cell
    sums = out.get().astype(np.int64)
    del keys, fences, out

    return sums[0], sums[1], sums[2], sums[3], total - z


_sms = {}


def count_grid():
    """Persistent CTAs of count_smem: one per streaming multiprocessor (its table's shared memory each: table_bytes)"""
    if "n" not in _sms:
        _sms["n"] = device()["sms"]
        _sms["smem"] = table_bytes(2 * BUCKETS)
        module().get_function("count_smem").max_dynamic_shared_size_bytes = _sms["smem"]
    return _sms["n"]


def count_smem(g, ka, bk, cnt, ids=None, row_cnt=None, col_cnt=None, valid=None):
    """Bucket counts of one grid with shared-memory privatized counters (count_smem); ids and row / column counts when given"""
    dummy_u16 = ids if ids is not None else cp.empty(1, dtype=cp.uint16)
    dummy_u64 = cp.empty(1, dtype=cp.uint64)
    n = count_grid()
    module().get_function("count_smem")((n,), (1024,), ka + g.tiles() + (np.int64(g.ntiles),) + bk +
                                        (np.int32(ids is not None), np.int32(row_cnt is not None), cnt, dummy_u16,
                                         row_cnt if row_cnt is not None else dummy_u64, col_cnt if col_cnt is not None else dummy_u64,
                                         valid), shared_mem=_sms["smem"])


def table_batches(layout, g, kargs, G, threads):
    """R's bucket tables of G grids, one batch ahead of the caller

    `table_batches` yields (grids, params, cell_base, cell_shift, key_args) per batch of SCREEN_BATCH grids: their indices, the (lo,
    cshift, mask, ncoarse, nb) rows, the cell tables on the GPU and each grid's key arguments (made once: in memory mode they hold
    the grid's key parts)

    The GPU samples a batch's keys (R's sample: every step-th entry of each block, column-major from its first) into one pinned copy;
    the core builds the tables on CPU threads without the GIL (make_buckets_batch) while the caller's GPU work on the batch before
    runs. kargs(k) gives grid k's key arguments.
    """
    if G == 0:
        return
    from concurrent.futures import ThreadPoolExecutor
    import cupyx
    from hypercom import _core
    mod = module()
    step = buckets.sample_step(layout.total)
    sfirst = buckets.sample_count(layout.sizes, step)
    ns = int(sfirst[-1])
    nbl = np.int64(len(layout.sizes))
    sfirst_gpu = cp.asarray(sfirst)
    P = min(SCREEN_BATCH, G)
    cells = 1 << buckets.COARSE_BITS
    skeys = cp.empty((P, ns), dtype=cp.uint64)
    hkeys = [cupyx.empty_pinned((P, ns), dtype=np.uint64) for _ in range(2)]
    cbase = [np.empty((P, cells), dtype=np.uint64) for _ in range(2)]
    cshift = [np.empty((P, cells), dtype=np.uint64) for _ in range(2)]
    params = [np.empty((P, 5), dtype=np.uint64) for _ in range(2)]

    kas = [None, None]

    def sample(batch, buf):
        kas[buf] = [kargs(k) for k in batch]
        for p in range(len(batch)):
            mod.get_function("sample_keys")((-(-ns // 256),), (256,), kas[buf][p] + (g.sizes, g.starts, g.offsets, sfirst_gpu, nbl,
                                                                                  np.int64(step), np.int64(ns), skeys[p]))
        skeys[:len(batch)].get(out=hkeys[buf][:len(batch)])

    def tables(buf, m):
        _core.make_buckets_batch(hkeys[buf][:m], ns, cbase[buf], cshift[buf], params[buf], threads)

    batches = [range(i, min(i + P, G)) for i in range(0, G, P)]
    with ThreadPoolExecutor(1) as pool:
        sample(batches[0], 0)
        fut = pool.submit(tables, 0, len(batches[0]))
        for bi, batch in enumerate(batches):
            buf = bi % 2
            fut.result()
            cb_gpu = cp.asarray(cbase[buf][:len(batch)])
            cs_gpu = cp.asarray(cshift[buf][:len(batch)])
            par = params[buf][:len(batch)].copy()
            ka = kas[buf]
            if bi + 1 < len(batches):
                sample(batches[bi + 1], 1 - buf)
                fut = pool.submit(tables, 1 - buf, len(batches[bi + 1]))
            yield batch, par, cb_gpu, cs_gpu, ka


class BucketWork:
    """Buffers of bucket ranking on the GPU, kept from grid to grid: counts, starts and cursors (32-bit), the entries' keys and
    positions by bucket (12 B per entry), the bucket lists and the four sums"""

    def __init__(self, layout):
        m = buckets.IDS_MAX + 2
        self.m = m
        self.cnt = cp.empty(m, dtype=cp.uint32)
        self.start = cp.empty(m + 1, dtype=cp.uint32)
        self.cursor = cp.empty(m, dtype=cp.uint32)
        self.bkeys = cp.empty(layout.total, dtype=cp.uint64)
        self.bpos = cp.empty(layout.total, dtype=cp.uint32)
        self.skeys = cp.empty(layout.total, dtype=cp.uint64)
        self.spos = cp.empty(layout.total, dtype=cp.uint32)
        self.nsup = -(-m // 256)
        self.scursor = cp.empty(self.nsup, dtype=cp.uint32)
        self.nch = cp.empty(self.nsup + 1, dtype=cp.uint32)
        self.chunks = cp.empty(3 * (layout.total // PCAP + self.nsup + 1), dtype=cp.uint32)
        self.lists = cp.empty(3 * m, dtype=cp.uint32)
        self.nl = cp.zeros(5, dtype=cp.uint32)
        self.wide = cp.empty(m, dtype=cp.uint32)
        self.out = cp.zeros((4, layout.n), dtype=cp.uint64)
        self.valid = cp.zeros(1, dtype=cp.uint64)
        self.flag = self.nl[4:5]
        self.spare = cp.zeros(1, dtype=cp.uint32)
        self.clear = cp.zeros(1, dtype=cp.uint32)
        self.total = cp.zeros(1, dtype=cp.uint64)


def partitioned_scatter(layout, g, w, ka, bk, m, flag):
    """Each valid entry's key and position into its bucket's slots in two partition passes (scatter_super, scatter_fine); both stop at once
    when flag (on the GPU) is set: the counts overflowed and the grid is counted again"""
    mod = module()
    pt = part_tiles(layout, g)
    nsup = -(-m // 256)
    sidx = cp.minimum(cp.arange(nsup, dtype=cp.int64) * 256, m)
    w.scursor[:nsup] = w.start[sidx]
    mod.get_function("scatter_super")((pt[0].size,), (PT,), ka + pt + (g.sizes, g.starts, g.offsets) + bk + (w.scursor, w.skeys, w.spos, flag),
                                      shared_mem=part_smem())
    mod.get_function("chunk_counts")((-(-nsup // 256),), (256,), (w.start, np.int64(m), np.int64(nsup), w.nch[1:]))
    w.nch[0] = 0
    w.nch[1:nsup + 1] = cp.cumsum(w.nch[1:nsup + 1])
    mod.get_function("make_chunks")((nsup,), (128,), (w.start, np.int64(m), np.int64(nsup), w.nch, w.chunks))
    nmax = layout.total // PCAP + nsup
    mod.get_function("scatter_fine")((nmax,), (PT,), (w.chunks, w.nch[nsup:]) + (w.skeys, w.spos) + bk + (w.cursor, w.bkeys, w.bpos, flag),
                                     shared_mem=part_smem())


_part = {}


def part_smem():
    if "smem" not in _part:
        out = cp.zeros(1, dtype=cp.uint32)
        module().get_function("part_smem_bytes")((1,), (1,), (out,))
        _part["smem"] = int(out.get()[0])
        for name in ("scatter_super", "scatter_fine"):
            module().get_function(name).max_dynamic_shared_size_bytes = _part["smem"]
    return _part["smem"]


def part_tiles(layout, g):
    """Tiles of PT rows x PCOLS columns (pass A of the partitioned scatter)"""
    if getattr(g, "ptiles", None) is None:
        tb, tr0, tc0 = [], [], []
        for blk, sz in enumerate(layout.sizes.tolist()):
            r = np.arange(0, sz, PT)
            c = np.arange(0, sz, PCOLS)
            tb.append(np.full(len(r) * len(c), blk))
            tr0.append(np.repeat(r, len(c)))
            tc0.append(np.tile(c, len(r)))
        g.ptiles = tuple(cp.asarray(np.concatenate(x).astype(np.int64)) for x in (tb, tr0, tc0))
    return g.ptiles


def bucket_rank_grid(layout, g, w, ka, par, cb_gpu, cs_gpu, out=None, K_out=None, global_count=False, status=None):
    """Integer rank sums and counts of one grid by bucket ranking

    `bucket_rank_grid` returns the row sums, row counts, column sums and column counts (NumPy) and K; or, given out (a zeroed 4 x n
    uint64 GPU array) and K_out (one uint64 on the GPU), adds them there and returns None, so many grids' sums come back at once

    Pass 1 counts each bucket's valid entries and each row's and column's (count_smem, shared-memory counts; count_cells32 when they
    overflow); a one-CTA scan gives each bucket's start (the valid entries below it); a two-pass partitioned scatter writes each entry's
    key and position into its bucket; each bucket is ranked in one CTA (rank_buckets0 / 1) and its entries' min ranks - 1 added to
    their rows and columns. Buckets above CAP1 entries or wider than 64 - IDX_BITS bits are ranked by a sort of their keys (add_ranks).
    The same integer sums as a global sort. One wait for the GPU per grid (the bucket lists' sizes and the overflow flag), or none
    with status (a GPU array of 5): the grid's list sizes and flag go there and the caller redoes the grids that need the fallbacks.
    """
    mod = module()
    rmod, smem = rank_module()
    lo, csh, mask, ncoarse, nb = (int(x) for x in par)
    bk = (np.uint64(lo), np.int64(csh), np.uint64(mask), np.int64(ncoarse), cb_gpu, cs_gpu, np.int64(nb))
    m = nb + 2
    nbl = np.int32(len(layout.sizes))
    sums = w.out if out is None else out
    total = w.total if K_out is None else K_out
    w.cnt[:m].fill(0)
    if out is None:
        sums.fill(0)
    w.nl.fill(0)
    w.valid.fill(0)
    if global_count:
        mod.get_function("count_cells32")((g.ntiles,), (TR,), ka + g.tiles() + bk + (w.cnt, sums[1], sums[3]))
        mod.get_function("scan_counts")((1,), (1024,), (w.cnt, np.int64(m), w.valid, w.spare, np.int32(0), w.total, w.start, total))
    else:
        count_smem(g, ka, bk, w.cnt, None, sums[1], sums[3], w.valid)
        mod.get_function("scan_counts")((1,), (1024,), (w.cnt, np.int64(m), w.valid, w.flag, np.int32(0), w.total, w.start, total))
    w.cursor[:m] = w.start[:m]
    partitioned_scatter(layout, g, w, ka, bk, m, w.clear if global_count else w.flag)
    mod.get_function("classify_buckets")((-(-m // 256),), (256,), (w.start, np.int64(m), np.int64(CAP0), np.int64(CAP1), w.lists, w.nl))
    args = (w.nl, w.start, w.bkeys, w.bpos, g.sizes, g.starts, g.offsets, nbl, sums[0], sums[2], w.wide, w.nl[3:])
    rmod.get_function("rank_buckets0")((m,), (256,), (w.lists,) + args, shared_mem=smem[0])
    rmod.get_function("rank_buckets1")((m,), (512,), (w.lists[m:],) + args, shared_mem=smem[1])
    if status is not None:
        status[:] = w.nl
        return None
    nl = w.nl.get()
    if nl[4]:
        STATS["recount"] += 1
        sums.fill(0)
        return bucket_rank_grid(layout, g, w, ka, par, cb_gpu, cs_gpu, out, K_out, global_count=True)
    rest = []
    if nl[2]:
        rest.append(w.lists[2 * m:2 * m + int(nl[2])])
    if nl[3]:
        rest.append(w.wide[:int(nl[3])])
    if rest:
        STATS["big_buckets"] += 1
        st = w.start.get()
        for d in cp.concatenate(rest).get().tolist():
            b0, b1 = int(st[d]), int(st[d + 1])
            keys = w.bkeys[b0:b1]
            order = cp.argsort(keys)
            sk = keys[order]
            rank = (b0 + cp.searchsorted(sk, sk, side="left")).astype(cp.uint64)
            pos = w.bpos[b0:b1][order]
            mod.get_function("add_ranks")((-(-(b1 - b0) // 256),), (256,), (rank, pos, np.int64(b1 - b0), g.sizes, g.starts, g.offsets,
                                                                            np.int64(len(layout.sizes)), sums[0], sums[2]))
    if out is not None:
        return None
    s4 = sums.get().astype(np.int64)

    return s4[0], s4[1], s4[2], s4[3], int(total.get()[0])


def rank_sums_gpu(layout, A, B, lig, rec, permute=True, method=None, threads=16):
    """Integer rank sums of every exact grid on the GPU, as the CPU kernel sums them (row sums, row counts, column sums, column counts); method "bucket" (bucket ranking, the
    default below 2^32 entries) or "sort" (a global sort, with the permutation or, permute=False, the fenced search)"""
    g = gpu_layout(layout)
    G = len(lig)
    sums = [np.zeros((G, layout.n), dtype=np.int64) for _ in range(4)]
    K = np.zeros(G, dtype=np.int64)
    kargs = grid_key_args(layout, g, A, B, lig, rec)
    if (method or rank_method(layout)) == "bucket":
        w = BucketWork(layout)
        for batch, par, cb_gpu, cs_gpu, kas in table_batches(layout, g, kargs, G, threads):
            for p, k in enumerate(batch):
                rs, rc, cs, cc, K[k] = bucket_rank_grid(layout, g, w, kas[p], par[p], cb_gpu[p], cs_gpu[p])
                sums[0][k], sums[1][k], sums[2][k], sums[3][k] = rs, rc, cs, cc
        return sums, K
    for k in range(G):
        rs, rc, cs, cc, K[k] = rank_grid_gpu(layout, g, kargs(k), permute)
        sums[0][k], sums[1][k], sums[2][k], sums[3][k] = rs, rc, cs, cc

    return sums, K


def rank_method(layout):
    """Bucket ranking below 2^32 entries (32-bit starts and positions) when its buffers fit, else the global sort"""
    if layout.total >= 2 ** 32:
        return "sort"
    return "bucket" if fits(layout, BUCKET_BYTES)[0] else "sort"


def fits(layout, per_entry):
    """Whether a layout's grids fit on the GPU whole (its blocks or tiles, unless already there, and per_entry bytes per entry), and the
    bytes they need"""
    need = resident_bytes(layout) + layout.total * per_entry + (64 << 20)
    if layout.gpu is not None or layout.gpu_blocks is not None or (layout.lam is not None and layout.lam.gpu_words is not None):
        need -= resident_bytes(layout)
    return card_fits(need, 0), need


def sweeps(layout, per_entry):
    """Whether a layout's grids go to the sweep kernels (kernel_sweep): made for them, or a factored influence matrix whose grids do
    not fit the GPU whole (per_entry bytes beside the blocks or tiles)"""
    if layout.use_sweep:
        return True
    from hypercom import influence
    from hypercom import kernel_sweep
    if isinstance(layout.inf_mat, influence.Influence) and not fits(layout, per_entry)[0] and gpu_budget() >= kernel_sweep.MIN_ROOM:
        layout.use_sweep = True
        return True
    return False


def score_grids_gpu(layout, A, B, lig, rec, threads, key_parts=None, order=None):
    """Score many grids on the GPU

    `score_grids_gpu` returns the sender and receiver scores of a list of grids

    This function takes the same arguments as score.score_grids_cpu and gives the same scores; in memory mode (a layout with
    tiles) key_parts(net, a, b) gives each grid's per-cell key parts (memory_mode.grid_keys). When the grids do not fit the GPU's memory it
    scores them on the CPU, with a message.

    Args:
        layout: A GridLayout from score.make_layout
        A: A float64 cell x ligand array in layout order
        B: A float64 receptor x cell array in layout order
        lig: An integer array of the column of A of each grid, -1 for the network score
        rec: An integer array of the row of B of each grid, -1 for the network score
        threads: An integer number of threads for the CPU fallback
        key_parts: A function giving c1, c2 of a grid (memory mode), or None
    Returns:
        A tuple of two float64 cell x grid arrays, sender and receiver, in layout order
    """
    if sweeps(layout, BUCKET_BYTES):
        from hypercom import kernel_sweep
        return kernel_sweep.score_grids(layout, A, B, lig, rec, threads, order)
    ok, need = fits(layout, SEARCH_BYTES)
    if not ok:
        cpu_fallback(layout, need, "scoring")
        if layout.lam is not None:
            from hypercom import memory_mode
            return in_order(memory_mode.score_grids_lambda(layout, A, B, lig, rec, threads), order)
        return in_order(score.score_grids_cpu(layout, A, B, lig, rec, threads), order)
    g = gpu_layout(layout)
    G = len(lig)
    n = layout.n
    kargs = grid_key_args(layout, g, A, B, lig, rec, key_parts)
    if rank_method(layout) == "bucket" and G > 0:
        w = BucketWork(layout)
        sums = cp.zeros((G, 4, n), dtype=cp.uint64)
        Ks = cp.zeros(G, dtype=cp.uint64)
        status = cp.zeros((G, 5), dtype=cp.uint32)
        kept = {}
        for batch, par, cb_gpu, cs_gpu, kas in table_batches(layout, g, kargs, G, threads):
            for p, k in enumerate(batch):
                bucket_rank_grid(layout, g, w, kas[p], par[p], cb_gpu[p], cs_gpu[p], sums[k], Ks[k:k + 1], status=status[k])
                kept[k] = (kas[p], par[p], cb_gpu[p], cs_gpu[p])
        st = status.get()
        for k in np.nonzero(st[:, 2] | st[:, 3] | st[:, 4])[0].tolist():
            sums[k].fill(0)
            bucket_rank_grid(layout, g, w, *kept[k], sums[k], Ks[k:k + 1])
        return tuple(finish(layout, "finish_scores", (sums, Ks), 2, G, order))
    permute = fits(layout, PERMUTE_BYTES)[0]
    sender = np.empty((n, G))
    receiver = np.empty((n, G))
    for k in range(G):
        rs, rc, cs, cc, K = rank_grid_gpu(layout, g, kargs(k), permute)
        denom = np.float64(K - 1)
        sender[:, k] = score.rank_mean(rs, rc, denom)
        receiver[:, k] = score.rank_mean(cs, cc, denom)

    return in_order((sender, receiver), order)


def screen_grids_gpu(layout, A, B, lig, rec, threads, key_parts=None, order=None):
    """Bound the sender and receiver scores of many grids on the GPU, as screen_cpu.screen_blocks (or memory_mode.screen_lambda in memory mode,
    with key_parts) bounds them; four cell x grid arrays in layout order

    Bucket tables one batch ahead on CPU threads (table_batches). Per grid (fewer than 2^32 entries): bucket counts in shared memory
    with each entry's bucket id (count_smem; a grid whose counts overflowed is counted again with global atomics), an exclusive scan,
    each bucket's two bounds packed in one word, and the bound sums from the ids (bound_ids). The integer sums stay on the GPU until
    the end.
    """
    if sweeps(layout, SCREEN_BYTES):
        if layout.lam is not None:
            from hypercom import memory_mode
            memory_mode.check_tiles(A, B, layout.lam.entries)
        from hypercom import kernel_sweep
        return kernel_sweep.screen_grids(layout, A, B, lig, rec, threads, order)
    ok, need = fits(layout, SCREEN_BYTES)
    if not ok:
        cpu_fallback(layout, need, "screening")
        if layout.lam is not None:
            from hypercom import memory_mode
            return in_order(memory_mode.screen_lambda(layout, A, B, lig, rec, threads), order)
        return in_order(screen_cpu.screen_blocks(layout, A, B, lig, rec, threads), order)
    if layout.lam is not None:
        from hypercom import memory_mode
        memory_mode.check_tiles(A, B, layout.lam.entries)
    mod = module()
    g = gpu_layout(layout)
    G = len(lig)
    n = layout.n
    if G == 0:
        return {nm: np.empty((n, 0)) for nm in screen_cpu.NAMES}
    small = layout.total < 2 ** 32
    kargs = grid_key_args(layout, g, A, B, lig, rec, key_parts)
    cnt =cp.empty(buckets.IDS_MAX + 2, dtype=cp.uint32 if small else cp.uint64)
    start = cp.empty(buckets.IDS_MAX + 3, dtype=cp.uint64)
    start2 = cp.empty(buckets.IDS_MAX + 2, dtype=cp.uint64)
    rows = cp.zeros((G, 3, n), dtype=cp.uint64)
    col3 = cp.zeros((G, 3 * n), dtype=cp.uint64)
    total = cp.zeros(G, dtype=cp.uint64)
    valid = cp.zeros(G, dtype=cp.uint64)
    flags = cp.zeros(G, dtype=cp.uint32)
    ids = cp.empty(layout.total if small else 1, dtype=cp.uint16)
    start32 = cp.empty(buckets.IDS_MAX + 3, dtype=cp.uint32)
    bound_ids = mod.get_function("bound_ids")
    bound_ids.preferred_shared_memory_carveout = 0

    def screen(grids, global_count):
        for batch, par, cb_gpu, cs_gpu, kas in table_batches(layout, g, lambda i: kargs(grids[i]), len(grids), threads):
            for p, i in enumerate(batch):
                k = grids[i]
                lo, csh, mask, ncoarse, nb = (int(x) for x in par[p])
                ka = kas[p]
                bk = (np.uint64(lo), np.int64(csh), np.uint64(mask), np.int64(ncoarse), cb_gpu[p], cs_gpu[p], np.int64(nb))
                cnt[:nb + 2].fill(0)
                start[0] = 0
                if small:
                    if global_count:
                        mod.get_function("count_ids32")((g.ntiles,), (TR,), ka + g.tiles() + bk + (cnt, ids))
                    else:
                        count_smem(g, ka, bk, cnt, ids, None, None, valid[k:k + 1])
                    mod.get_function("scan_counts")((1,), (1024,), (cnt, np.int64(nb + 2), valid[k:k + 1], flags[k:k + 1], np.int32(0), start2,
                                                                  start32, total[k:k + 1]))
                    bound_ids((g.ntiles,), (TR,), (ids,) + g.tiles() + (start32, rows[k, 0], rows[k, 1], rows[k, 2], col3[k]))
                    continue
                else:
                    mod.get_function("count_buckets")((g.ntiles,), (TR,), ka + g.tiles() + bk + (cnt,))
                    cp.cumsum(cnt[:nb + 2], out=start[1:nb + 3])
                    mod.get_function("bound_sums")((g.ntiles,), (TR,), ka + g.tiles() + bk + (start, rows[k, 0], rows[k, 1], rows[k, 2],
                                                                                             col3[k]))
                total[k] = start[nb + 2]

    screen(list(range(G)), False)
    if small:
        bad = np.nonzero(flags.get())[0]
        if len(bad):
            STATS["recount"] += len(bad)
            rows[bad] = 0
            col3[bad] = 0
            screen([int(k) for k in bad], True)
    return dict(zip(screen_cpu.NAMES, finish(layout, "finish_bounds", (rows, col3, total, cp.asarray(layout.sizes), cp.asarray(layout.row_sample)), 4,
                                  G, order), strict=True))


def in_order(res, order):
    """Cell x grid arrays (a tuple, or a dict of them) with their rows in the given order (None: as they are)"""
    if order is None:
        return res
    if isinstance(res, dict):
        return {k: v[order] for k, v in res.items()}
    return tuple(v[order] for v in res)


def finish(layout, kernel, args, nout, G, order):
    """Divide the grids' integer sums on the GPU (finish_bounds / finish_scores: the CPU's divisions) into nout cell x grid arrays in the
    given cell order (layout order by default), one copy back"""
    n = layout.n
    order = cp.asarray(np.arange(n) if order is None else np.asarray(order), dtype=cp.int64)
    out = cp.empty((nout, n, G), dtype=cp.float64)
    if G > 0:
        module().get_function(kernel)((-(-(n * G) // 256),), (256,), args + (order, np.int64(G), np.int64(n), out))
    res = out.get()
    return [res[q] for q in range(nout)]
