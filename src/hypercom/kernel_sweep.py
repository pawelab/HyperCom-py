"""Grid kernels on the GPU for layouts larger than the card: the shared values in chunks, swept once per batch of grids

The values every grid of a layout reads, F's within-sample blocks (exact kernels) or Λ's tiles (memory mode), are made on the GPU from
the woodbury factors in chunks (hypercom-core gpu/sweep.cuh: fill_panel, lambda_chunk; the arithmetic of grid.cuh's builds, so the same
values): a panel of whole columns of one block (F), or a run of whole tile columns of one block (Λ, each chunk with its own base). The
chunks stay on the GPU when they fit, else in pinned host memory, copied in while the chunk before is worked on.

Screening (screen_grids): R's bucket table of each grid from R's key sample (the sampled entries' values gathered once per layout), a
count sweep, the buckets' starts, a bounds sweep: the bounds of screen_cpu bit for bit.

Exact ranks (score_grids): the bucket counts, then for each grid passes over runs of its buckets: bucket ranking (rank_buckets: the
run's keys and cell pairs emitted into a pool, ranked per fine bucket), or in memory mode with Λ in host memory fine-bucket passes
(rank_fine: 32-bit keys, no cell pairs). Each key's min rank - 1 (the valid keys of the buckets below plus its place) is added to its
row and column: the same integer sums as the other kernels at any number of passes.
"""
import numpy as np

from hypercom import buckets
from hypercom import kernel_gpu
from hypercom import memory_mode
from hypercom import screen_cpu

cp = kernel_gpu.cp

STR = 128
STC = 32
MM_STRIDE = 65536
CHUNK_BYTES = 256 << 20
LAM_UNSET = np.iinfo(np.int64).min
GRIDS = 128
BATCH = 256
MIN_ROOM = 2 << 30
NBUF = 2
RESERVE = 256 << 20
_SWEEP = False
_HOST = False
_PAGEABLE = False
_POOL = 0

SOURCE = kernel_gpu.read_cuda("sweep.cuh")
_module = None


def module():
    global _module
    if _module is None:
        _module = cp.RawModule(code=SOURCE, options=kernel_gpu.nvrtc_options(kernel_gpu.div_option()))
        for name in ("sweep_count_l", "sweep_count_f"):
            _module.get_function(name).max_dynamic_shared_size_bytes = STR * STC * 8
    return _module


def chunk_bytes():
    return CHUNK_BYTES


def work_bytes(sizes):
    """GPU bytes the sweeps need beside the store at most: per batch of GRIDS grids their key parts (16 B per cell), sums and finished
    bounds or scores (80 B per cell), and their sampled keys or bucket starts, whichever is more; R's key sample (24 B per sampled
    entry). Store keeps the store on the GPU, and kernel_gpu.memory_mode_on_gpu takes exact mode, only with this much room beside it;
    a store on the GPU streams no chunks (no NBUF buffers), the pool's limit leaves the CUDA context its room (kernel_gpu.MIN_LEFT),
    and an out-of-memory beside the store still moves it to host memory (on_gpu)"""
    sizes = np.asarray(sizes, dtype=np.int64)
    n = int(sizes.sum())
    ns = int(buckets.sample_count(sizes, buckets.sample_step(int((sizes ** 2).sum())))[-1])

    return GRIDS * (96 * n + max(8 * ns, 32 * MM_STRIDE)) + 24 * ns


def wanted():
    """Whether layouts that fit the GPU still take the sweep kernels (_SWEEP, set by tests)"""
    return _SWEEP


class Chunk:
    """One chunk: its block (size s, first cell st), its columns [c0, c1), its tile columns [J0, J1) (Λ), its place in the store
    (offset and length in elements: float64 for F, uint16 words for Λ), its base (Λ) and its regions of STR x STC entries"""

    def __init__(self, blk, s, st, c0, c1, J0, J1, off, size):
        self.blk = blk
        self.s = s
        self.st = st
        self.c0 = c0
        self.c1 = c1
        self.J0 = J0
        self.J1 = J1
        self.off = off
        self.size = size
        self.cbase = 0
        self.r0 = None
        self.cc = None
        self.nreg = 0


def plan_chunks(layout, lam):
    """The chunks of a layout's blocks: column panels of about CHUNK_BYTES (F) or runs of tile columns (Λ); with their regions"""
    target = chunk_bytes()
    chunks = []
    off = 0
    for blk, s in enumerate(layout.sizes.tolist()):
        st = int(layout.starts[blk])
        if s == 0:
            continue
        if not lam:
            w = max(STC, (target // (8 * s)) // STC * STC)
            for c0 in range(0, s, w):
                c1 = min(c0 + w, s)
                chunks.append(Chunk(blk, s, st, c0, c1, 0, 0, off, s * (c1 - c0)))
                off += s * (c1 - c0)
            continue
        T = -(-s // 8)
        J0 = 0
        while J0 < T:
            J1 = J0 + 1
            while J1 < T and memory_mode.TILE_BYTES * (J1 + 1) * (J1 + 2) // 2 - memory_mode.TILE_BYTES * J0 * (J0 + 1) // 2 <= target:
                J1 += 1
            words = 3 * 64 * (J1 * (J1 + 1) // 2 - J0 * (J0 + 1) // 2)
            chunks.append(Chunk(blk, s, st, 8 * J0, min(8 * J1, s), J0, J1, off, words))
            off += words
            J0 = J1
    for ch in chunks:
        r0, cc = [], []
        for c in range(ch.c0, ch.c1, STC):
            rmax = min(ch.s, ((min(c + STC, ch.c1) - 1) | 7) + 1) if lam else ch.s
            rows = np.arange(0, rmax, STR)
            r0.append(rows)
            cc.append(np.full(len(rows), c))
        ch.r0 = np.concatenate(r0).astype(np.int32)
        ch.cc = np.concatenate(cc).astype(np.int32)
        ch.nreg = len(ch.r0)

    return chunks, off


class Store:
    """The chunks of a layout's shared values (F blocks or Λ tiles) on the GPU or in pinned host memory, with R's sample of them"""

    def __init__(self, inf_mat, layout, lam=None):
        self.lam = lam is not None
        self.layout = layout
        self.chunks, size = plan_chunks(layout, self.lam)
        dtype = np.uint16 if self.lam else np.float64
        itemsize = np.dtype(dtype).itemsize
        self.nbytes = size * itemsize
        f = kernel_gpu.gpu_factors(inf_mat)
        self.resident = not _HOST and self.nbytes + work_bytes(layout.sizes) <= kernel_gpu.gpu_budget()
        self.pinned = False
        if self.resident:
            self.data = cp.empty(size, dtype=dtype)
        else:
            self.data, self.pinned = host_array(size, dtype, layout.verbose)
        self.max_size = max(ch.size for ch in self.chunks)
        for ch in self.chunks:
            ch.r0_gpu = cp.asarray(ch.r0)
            ch.cc_gpu = cp.asarray(ch.cc)
        cell = np.ascontiguousarray(layout.node_idx, dtype=np.int32)
        mod = module()
        if self.lam:
            self.build_lambda(f, cell, lam, mod)
        else:
            self.build_blocks(f, cell, mod)
        self.sample()

    def build_blocks(self, f, cell, mod):
        buf = cp.empty(self.max_size, dtype=cp.float64)
        for ch in self.chunks:
            st = ch.st
            cell_b = cp.asarray(cell[st:st + ch.s])
            w = ch.c1 - ch.c0
            out = self.data[ch.off:ch.off + ch.size] if self.resident else buf[:ch.size]
            mod.get_function("fill_panel")((-(-w // 32), -(-ch.s // 32)), (256,), (cell_b, np.int64(ch.s), np.int64(ch.c0), np.int64(w),
                                                                               f["nptr"], f["nedge"], f["ny"], f["Zen"], np.int64(f["N"]),
                                                                               f["rs"], f["delta"], np.float64(f["r"]),
                                                                               np.float64(f["rc"]), out))
            if not self.resident:
                out.get(out=self.data[ch.off:ch.off + ch.size])

    def build_lambda(self, f, cell, lam, mod):
        sh = 52 - lam.p
        D = np.ascontiguousarray(lam.D, dtype=np.float64)
        tmp = cp.empty(self.max_size // 3, dtype=cp.int64)
        words = cp.empty(self.max_size, dtype=cp.uint16)
        bad = cp.zeros(1, dtype=cp.uint32)
        wide = cp.zeros(1, dtype=cp.uint32)
        for ch in self.chunks:
            st = ch.st
            cell_b = cp.asarray(cell[st:st + ch.s])
            Dn = cp.asarray(D[st:st + ch.s])
            n6 = ch.size // 3
            t = tmp[:n6]
            t.fill(LAM_UNSET)
            mm = cp.asarray(np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64))
            jlo, jhi = ch.c0, ch.c1
            nlb0 = -(-(jhi - jlo) // 256)
            nlb1 = -(-min(ch.s, 8 * ch.J1) // 256)
            for ps, rows, nlb in ((0, jhi, nlb0), (1, jhi - jlo, nlb1)):
                mod.get_function("lambda_chunk")((rows * nlb,), (256,), (np.int32(ps), cell_b, np.int64(ch.s), np.int64(ch.J0), np.int64(ch.J1),
                                                                         np.int64(nlb), f["nptr"], f["nedge"], f["ny"], f["Zen"],
                                                                         np.int64(f["N"]), Dn, np.float64(f["rc"]), np.int32(sh), t, mm,
                                                                         bad))
            ch.cbase = memory_mode.gpu_lambda_base(mm, bad, lam.entries)
            out = self.data[ch.off:ch.off + ch.size] if self.resident else words[:ch.size]
            mod.get_function("lambda_chunk_write")((-(-n6 // 256),), (256,), (t, np.int64(n6), np.int64(ch.cbase), out, wide))
            if not self.resident:
                out.get(out=self.data[ch.off:ch.off + ch.size])
        if int(wide.get()[0]):
            raise kernel_gpu.internal_error("a memory-mode key outside its chunk's range")
        del tmp, words

    def sample(self):
        """R's key sample of the layout (every step-th entry of each block, column-major from its first): the entries' layout cells
        and values (Λ in full, or F's bits as int64), on the GPU"""
        layout = self.layout
        self.step = buckets.sample_step(layout.total)
        sfirst = buckets.sample_count(layout.sizes, self.step)
        self.ns = int(sfirst[-1])
        si, sj, val = [], [], []
        by_blk = {}
        for ch in self.chunks:
            by_blk.setdefault(ch.blk, []).append(ch)
        for blk, s in enumerate(layout.sizes.tolist()):
            if s == 0:
                continue
            st = int(layout.starts[blk])
            q = np.arange(int(sfirst[blk + 1] - sfirst[blk]), dtype=np.int64) * self.step
            jj = q // s
            ii = q - jj * s
            si.append(st + ii)
            sj.append(st + jj)
            chs = by_blk[blk]
            if self.lam:
                swap = (ii >> 3) > (jj >> 3)
                ti = np.where(swap, jj, ii)
                tj = np.where(swap, ii, jj)
                J = tj >> 3
                starts = np.array([c.J0 for c in chs])
                k = np.searchsorted(starts, J, side="right") - 1
                J0 = starts[k]
                offs = np.array([c.off for c in chs])[k]
                cbase = np.array([c.cbase for c in chs], dtype=np.int64)[k]
                w = offs + 3 * (64 * (J * (J + 1) // 2 + (ti >> 3) - J0 * (J0 + 1) // 2) + 8 * (tj & 7) + (ti & 7))
                v = self.gather(w, 3).astype(np.int64)
                val.append(cbase + (v[:, 0] | (v[:, 1] << 16) | (v[:, 2] << 32)))
            else:
                starts = np.array([c.c0 for c in chs])
                k = np.searchsorted(starts, jj, side="right") - 1
                c0 = starts[k]
                offs = np.array([c.off for c in chs])[k]
                w = offs + (jj - c0) * s + ii
                val.append(self.gather(w, 1)[:, 0].view(np.int64))
        self.si = cp.asarray(np.concatenate(si))
        self.sj = cp.asarray(np.concatenate(sj))
        self.sval = cp.asarray(np.ascontiguousarray(np.concatenate(val), dtype=np.int64))

    def to_host(self):
        """Move the store from the GPU to host memory (kernel_sweep.on_gpu: the sweeps ran out of GPU memory beside it); results the
        same, the sweeps then copy its chunks in"""
        import gc
        host, self.pinned = host_array(self.data.size, self.data.dtype, self.layout.verbose)
        self.data.get(out=host)
        self.data = host
        self.resident = False
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        if self.layout.verbose:
            print(f"  the GPU ran out of memory beside the influence values ({self.nbytes / 2**30:.1f} GiB): moved them to host memory "
                  "(slower, same results)", flush=True)

    def gather(self, w, k):
        """Elements w, w + 1, ..., w + k - 1 of the store for each w (a NumPy array: rows of k)"""
        idx = w[:, None] + np.arange(k)[None, :]
        if self.resident:
            return self.data[cp.asarray(idx)].get()
        return np.asarray(self.data)[idx]

    def sweep(self, launch):
        """Run launch(chunk, values) over every chunk; host chunks are copied in on a second stream, NBUF ahead, into NBUF buffers"""
        if self.resident:
            for ch in self.chunks:
                launch(ch, self.data[ch.off:ch.off + ch.size])
            return
        nbuf = NBUF
        if not hasattr(self, "bufs"):
            self.bufs = [cp.empty(self.max_size, dtype=self.data.dtype) for _ in range(nbuf)]
            self.copy_stream = cp.cuda.Stream(non_blocking=True)
        bufs, cs = self.bufs, self.copy_stream
        cur = cp.cuda.get_current_stream()
        prior = cur.record()
        done = [prior] * nbuf
        ready = [None] * nbuf

        def issue(k):
            b = k % nbuf
            ch = self.chunks[k]
            if done[b] is not None:
                cs.wait_event(done[b])
            bufs[b][:ch.size].set(self.data[ch.off:ch.off + ch.size], stream=cs)
            ready[b] = cs.record()

        n = len(self.chunks)
        for k in range(min(nbuf, n)):
            issue(k)
        for k, ch in enumerate(self.chunks):
            b = k % nbuf
            cur.wait_event(ready[b])
            launch(ch, bufs[b][:ch.size])
            done[b] = cur.record()
            if k + nbuf < n:
                issue(k + nbuf)


def host_array(size, dtype, verbose=False):
    """The store's host memory: pinned (copied to the GPU at full speed while it works), or, when the system cannot pin that much
    (or _PAGEABLE, set by tests), ordinary memory, with a message when verbose (slower copies); and whether it is pinned"""
    import cupyx
    if not _PAGEABLE:
        try:
            return cupyx.empty_pinned(size, dtype=dtype), True
        except (cp.cuda.runtime.CUDARuntimeError, MemoryError, OSError):
            pass
    if verbose:
        print(f"  could not pin {size * np.dtype(dtype).itemsize / 2**30:.1f} GiB of host memory for the GPU: using ordinary memory "
              "(slower copies)", flush=True)

    return np.empty(size, dtype=dtype), False


def max_chunk(chunks):
    return max(ch.size for ch in chunks) if chunks else 0


def chunk_args(store, ch, values):
    """The chunk part of a sweep kernel's arguments"""
    if store.lam:
        F, words = cp.zeros(1), values
    else:
        F, words = values, cp.zeros(1, dtype=cp.uint16)
    return (F, words, np.int64(ch.s), np.int64(ch.st), np.int64(ch.c0), np.int64(ch.c1), np.int64(ch.J0), np.int64(ch.cbase), ch.r0_gpu,
            ch.cc_gpu)


class GridBatch:
    """A batch of grids on the GPU: their key parts (Λ: c1, c2 and the sign; F: a, b and the network flags) and bucket tables"""

    def __init__(self, store, layout, A, B, lig, rec, threads):
        n = layout.n
        self.G = G = len(lig)
        self.n = n
        z_i = cp.zeros(1, dtype=cp.int64)
        z_f = cp.zeros(1)
        if store.lam:
            lam = layout.lam
            sh = 52 - lam.p
            lD52 = cp.asarray(lam.lD52)
            kD = cp.asarray(lam.kD)
            self.c1 = cp.empty((G, n), dtype=cp.int64)
            self.c2 = cp.empty((G, n), dtype=cp.int64)
            sgn = np.ones(G, dtype=np.int64)
            fn = module().get_function("key_parts")
            ones = cp.ones(n)
            At = cp.asarray(np.ascontiguousarray(A.T)) if A.shape[1] else None
            Bc = cp.asarray(np.ascontiguousarray(B)) if B.shape[0] else None
            for g in range(G):
                net = lig[g] < 0
                a = ones if net else At[lig[g]]
                b = ones if net else Bc[rec[g]]
                sgn[g] = -1 if net else 1
                fn((-(-n // 256),), (256,), (a, b, lD52, kD, np.int32(net), np.int64(n), np.int32(sh), self.c1[g], self.c2[g]))
            self.sgn = cp.asarray(sgn)
            self.args = (np.int32(G), np.int64(n), self.c1, self.c2, self.sgn, z_f, z_f, cp.zeros(1, dtype=cp.int32))
        else:
            At = np.ascontiguousarray(A.T)
            Bc = np.ascontiguousarray(B)
            a = np.ones((G, n))
            b = np.ones((G, n))
            net = np.zeros(G, dtype=np.int32)
            for g in range(G):
                if lig[g] < 0:
                    net[g] = 1
                else:
                    a[g] = At[lig[g]]
                    b[g] = Bc[rec[g]]
            self.a = cp.asarray(a)
            self.b = cp.asarray(b)
            self.net = cp.asarray(net)
            self.args = (np.int32(G), np.int64(n), z_i, z_i, z_i, self.a, self.b, self.net)
        self.tables(store, threads)

    def tables(self, store, threads):
        """R's bucket table of each grid from its sampled keys (made on CPU threads by the core)"""
        from hypercom import _core
        import cupyx
        G, ns = self.G, store.ns
        suffix = "l" if store.lam else "f"
        skeys = cp.empty((G, ns), dtype=cp.uint64)
        module().get_function("sample_keys_" + suffix)((-(-ns // 256),), (256,), self.args + (store.sval, store.si, store.sj, np.int64(ns),
                                                                                             skeys))
        host = cupyx.empty_pinned((G, ns), dtype=np.uint64)
        skeys.get(out=host)
        del skeys
        cells = 1 << buckets.COARSE_BITS
        cb = np.empty((G, cells), dtype=np.uint64)
        cs = np.empty((G, cells), dtype=np.uint64)
        params = np.empty((G, 5), dtype=np.uint64)
        _core.make_buckets_batch(host, ns, cb, cs, params, threads)
        self.params = params
        self.cb = cb
        self.cs = cs
        self.nb = params[:, 4].astype(np.int64)
        self.targs = (cp.asarray(params), cp.asarray(cb), cp.asarray(cs))

    def subset(self, g):
        """A GridBatch of grid g alone (views of this batch's arrays): ranking passes take one grid at a time, as a pass's keys must
        be made for every grid of a sweep and a grid's passes grow with the grids that share the pool"""
        import copy
        one = copy.copy(self)
        one.G = 1
        one.args, one.targs = self.one(g)
        for name in ("c1", "c2", "sgn", "a", "b", "net"):
            if hasattr(self, name):
                setattr(one, name, getattr(self, name)[g:g + 1])
        one.params = self.params[g:g + 1]
        one.cb = self.cb[g:g + 1]
        one.cs = self.cs[g:g + 1]
        one.nb = self.nb[g:g + 1]
        return one

    def one(self, g):
        """The kernel arguments of grid g alone (grid and table parts)"""
        a = self.args
        rows = tuple(x[g:g + 1] if isinstance(x, cp.ndarray) and x.ndim and x.shape[0] == self.G else x for x in a[2:])
        return (np.int32(1), a[1]) + rows, tuple(x[g:g + 1] for x in self.targs)

    def shifts(self, g):
        """Each bucket's key width (bits) in grid g's table: the shift of its coarse cell; 0 for the catch-alls"""
        lo, cshift, mask, ncoarse, nb = (int(x) for x in self.params[g])
        out = np.zeros(nb + 2, dtype=np.int64)
        cs = self.cs[g, :ncoarse].astype(np.int64)
        cb = self.cb[g, :ncoarse].astype(np.int64)
        per = (mask >> cs) + 1
        first = np.repeat(cb, per)
        step = np.arange(int(per.sum())) - np.repeat(np.cumsum(per) - per, per)
        out[first + step] = np.repeat(cs, per)
        out[0] = 0
        out[nb + 1] = 0
        return out


def launch_sweep(store, name, batch, extra):
    """Sweep kernel name (_l or _f by the store) over every chunk with the batch's grids and the extra arguments"""
    fn = module().get_function(name + ("_l" if store.lam else "_f"))
    smem = STR * STC * 8

    def launch(ch, values):
        if ch.nreg:
            fn((ch.nreg,), (STR,), chunk_args(store, ch, values) + batch.args + batch.targs + extra, shared_mem=smem)

    store.sweep(launch)


def launch_plain(store, name, args):
    """Sweep kernel name (_l or _f) over every chunk with the given arguments after the chunk's"""
    fn = module().get_function(name + ("_l" if store.lam else "_f"))
    fn.max_dynamic_shared_size_bytes = STR * STC * 8
    smem = STR * STC * 8

    def launch(ch, values):
        if ch.nreg:
            fn((ch.nreg,), (STR,), chunk_args(store, ch, values) + args, shared_mem=smem)

    store.sweep(launch)


SLICE_BYTES = 24 << 20
WIDE_THREADS = 4 * STR
LANES_THREADS = 8 * STR
TOO_MANY_TIES = ("2^32 or more cell pairs fall in one narrow range of keys, too many for memory mode's ranking on the GPU; "
                 "run with backend='cpu'")
TOO_LARGE = ("too many cells per sample for screening on the GPU, which takes fewer than 2^40 cell pairs within samples (about a "
             "million cells in one sample): run with backend='cpu', or split the cells into more samples (this changes the results: "
             "cells are compared only within their sample)")


def table16():
    """screen_count's shared-memory table: 16-bit counters in pairs (kernel_gpu.table_bytes)"""
    return kernel_gpu.table_bytes(2 * MM_STRIDE)


def table32():
    """screen_count32's shared-memory table: 32-bit counters"""
    return kernel_gpu.table_bytes(4 * MM_STRIDE)


def slice_default():
    """Slice bytes: half the card's L2 cache, SLICE_BYTES when the card does not say"""
    l2 = int(kernel_gpu.device()["l2"]) or 2 * SLICE_BYTES

    return max(1 << 20, l2 // 2)


def launch_slices(store, name, G, args, smem=0, per_sm=1, threads=WIDE_THREADS):
    """One-grid-per-CTA sweep kernel name (_l or _f by the store) over every chunk in slices of about half the L2 cache (regions in a
    row, so a slice stays in the cache while the batch's grids read it): G x k CTAs per slice, k CTAs per grid (at least per_sm CTAs
    per multiprocessor)"""
    fn = module().get_function(name + ("_l" if store.lam else "_f"))
    itemsize = store.data.dtype.itemsize
    if smem:
        fn.max_dynamic_shared_size_bytes = smem
    if smem == 0 and threads == LANES_THREADS:
        fn.preferred_shared_memory_carveout = 0
    k = max(1, -(-per_sm * kernel_gpu.device()["sms"] // G))
    slice_bytes = slice_default()

    def launch(ch, values):
        if not ch.nreg:
            return
        per = max(1, int(slice_bytes * ch.nreg // max(1, itemsize * ch.size)))
        for r0 in range(0, ch.nreg, per):
            fn((G * k,), (threads,), chunk_args(store, ch, values) + (np.int64(r0), np.int64(min(per, ch.nreg - r0)), np.int32(k)) + args,
               shared_mem=smem)

    store.sweep(launch)


def sort_with_permutation(keys):
    """Sort keys in place and return the permutation (uint64; kernel_gpu.permutation_sort, or CuPy's argsort where this CuPy has no
    thrust entry point)"""
    idx = kernel_gpu.permutation_sort(keys)
    if idx is None:
        idx = cp.argsort(keys).astype(cp.uint64)
        keys[...] = keys[idx]

    return idx


def recount(store, batch):
    """Each grid's bucket counts in 64 bits (sweep_count), for a batch whose 32-bit counts do not add up (a bucket of 2^32 entries or
    more): G x MM_STRIDE uint64 on the GPU"""
    c64 = cp.zeros((batch.G, MM_STRIDE), dtype=cp.uint64)
    dummy = cp.zeros(1, dtype=cp.uint64)
    launch_sweep(store, "sweep_count", batch, (c64, np.int32(0), dummy, dummy))

    return c64


def slice_args(store, batch, params, cellw):
    """The grid part of a one-grid-per-CTA kernel's arguments (memory mode: c1, c2, sign; exact: a, b, network flags) and the tables"""
    if store.lam:
        return (np.int32(batch.G), np.int64(batch.n), batch.c1, batch.c2, batch.sgn, params, cellw)
    return (np.int32(batch.G), np.int64(batch.n), batch.a, batch.b, batch.net, params, cellw)


def packed_cells(batch):
    """The batch's table parameters and each grid's coarse cells packed in 32 bits (base | shift << 16), as the one-grid-per-CTA
    kernels read them"""
    params, cb, cs = batch.targs

    return params, (cs.astype(cp.uint32) << 16) | cb.astype(cp.uint32)


def screen_batch(store, batch, rows, col3, total):
    """Screen one batch: bucket counts (screen_count, exact 16-bit counters in shared memory; a batch whose 32-bit counts do not add up
    to its valid entries is counted again), the buckets' starts in two levels and the bounds (screen_bounds; screen_bounds_wide with
    64-bit starts when a group of 256 buckets spans 2^32 entries or more)"""
    Gb = batch.G
    lay = store.layout
    if lay.total >= 1 << 40:
        raise ValueError(TOO_LARGE)
    params, cellw = packed_cells(batch)
    gargs = slice_args(store, batch, params, cellw)
    cnt = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
    valid = cp.zeros(Gb, dtype=cp.uint64)
    sizes = lay.sizes.astype(np.int64)
    if store.lam:
        valid.fill(int((sizes * (sizes - 1)).sum()))
        launch_slices(store, "screen_count", Gb, gargs + (cnt,), table16(), 1, LANES_THREADS)
    else:
        launch_slices(store, "screen_count", Gb, gargs + (cnt, valid), table16(), 1, LANES_THREADS)
    start = cp.zeros((Gb, MM_STRIDE + 1), dtype=cp.uint64)
    cp.cumsum(cnt.astype(cp.uint64), axis=1, out=start[:, 1:])
    del cnt
    bad = np.flatnonzero(start[:, MM_STRIDE].get() != valid.get())
    if len(bad) and store.lam:
        c32 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
        launch_slices(store, "screen_count32", Gb, gargs + (c32,), table32(), 1)
        cp.cumsum(c32.astype(cp.uint64), axis=1, out=start[:, 1:])
        del c32
        bad = np.flatnonzero(start[:, MM_STRIDE].get() != valid.get())
    if len(bad):
        cp.cumsum(recount(store, batch), axis=1, out=start[:, 1:])
    wide = cp.zeros(1, dtype=cp.uint32)
    sbase = cp.empty((Gb, MM_STRIDE // 256 + 1), dtype=cp.uint64)
    soff = cp.empty((Gb, MM_STRIDE + 1), dtype=cp.uint32)
    module().get_function("split_starts")((-(-Gb * (MM_STRIDE + 1) // 256),), (256,), (start, np.int64(Gb), sbase, soff, wide))
    if int(wide.get()[0]) == 0:
        launch_slices(store, "screen_bounds", Gb, gargs + (sbase, soff, rows, col3), 0, 1, LANES_THREADS)
    else:
        del sbase, soff
        S2 = cp.empty((Gb, MM_STRIDE, 2), dtype=cp.uint64)
        module().get_function("pair_starts")((-(-Gb * MM_STRIDE // 256),), (256,), (start, np.int64(Gb), S2))
        if store.lam:
            launch_slices(store, "screen_bounds_wide", Gb, gargs + (S2, rows, col3), 0, 3)
        else:
            launch_plain(store, "screen_bounds_wide", batch.args + (params, cellw, S2, rows, col3))
    if store.lam:
        per_cell = cp.asarray(np.repeat(sizes, sizes).astype(np.uint64))
        rows[:, 2, :] = per_cell - 1
        col3.reshape(Gb, -1, 3)[:, :, 2] = 1
    total[...] = start[:, MM_STRIDE]


def screen_grids(layout, A, B, lig, rec, threads, order=None):
    """Bound the sender and receiver scores of many grids by sweeps of the layout's chunks; four cell x grid arrays (as
    kernel_gpu.screen_grids_gpu), finished batch by batch so the GPU holds one batch's sums"""
    store = store_of(layout)
    G = len(lig)
    n = layout.n
    out = [np.empty((n, G)) for _ in screen_cpu.NAMES]
    for b0 in range(0, G, GRIDS):
        b1 = min(b0 + GRIDS, G)
        res = on_gpu(store, lambda: screen_batch_bounds(store, layout, A, B, lig[b0:b1], rec[b0:b1], threads, order))
        for q in range(len(out)):
            out[q][:, b0:b1] = res[q]

    return dict(zip(screen_cpu.NAMES, out, strict=True))


def screen_batch_bounds(store, layout, A, B, lig, rec, threads, order):
    """The four bound arrays (cell x grid, host) of one batch of grids"""
    Gb = len(lig)
    n = layout.n
    rows = cp.zeros((Gb, 3, n), dtype=cp.uint64)
    col3 = cp.zeros((Gb, 3 * n), dtype=cp.uint64)
    total = cp.zeros(Gb, dtype=cp.uint64)
    batch = GridBatch(store, layout, A, B, lig, rec, threads)
    screen_batch(store, batch, rows, col3, total)
    del batch

    return kernel_gpu.finish(layout, "finish_bounds", (rows, col3, total, cp.asarray(layout.sizes), cp.asarray(layout.row_sample)), 4,
                             Gb, order)


def on_gpu(store, fn):
    """fn(), run again once with the store moved to host memory if the GPU ran out of memory while the store was on it (Store keeps it
    there only with work_bytes of room beside it, which should be enough); CuPy's out of memory otherwise stops with OUT_OF_MEMORY"""
    try:
        return fn()
    except MemoryError as e:
        if not store.resident:
            raise_memory(e)
    store.to_host()
    try:
        return fn()
    except MemoryError as e:
        raise_memory(e)


def raise_memory(e):
    """Raise OUT_OF_MEMORY for CuPy's out of GPU memory (a MemoryError), else the error itself"""
    if isinstance(e, cp.cuda.memory.OutOfMemoryError):
        raise MemoryError(kernel_gpu.OUT_OF_MEMORY) from e
    raise e


def pool_capacity(store, per_entry, extra=0):
    """Pool entries that fit beside the store (when on the GPU), the sweeps' buffers and extra bytes (_POOL, set by tests, sets it):
    within the memory CuPy's pool can still take from the card (kernel_gpu.fresh_room), not its free blocks, which after
    free_all_blocks are the unused ends of chunks still in use and cannot hold a pass array (60k: 0.6 GB of them; 200k on an H200,
    job 9080009: more than the 1 GiB RESERVE of then, so the pool's last array ran out of memory; RESERVE 256 MiB since: the
    per-pass arrays are small and the largest whole-sorted bucket comes as extra)"""
    import gc
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    free = kernel_gpu.fresh_room() - RESERVE - extra
    if not store.resident:
        free -= NBUF * store.max_size * store.data.dtype.itemsize
    cap = _POOL or free // per_entry
    if not _POOL and cap < 1 << 20:
        raise MemoryError(kernel_gpu.OUT_OF_MEMORY)
    return int(cap)


def plan_passes(cnt, nb, cap):
    """Each grid's runs of buckets of at most cap keys: a list per grid of (d0, d1, keys, keys below)"""
    plans = []
    for g in range(cnt.shape[0]):
        c = cnt[g, :int(nb[g]) + 2]
        runs = []
        d0 = 0
        below = 0
        acc = 0
        for d in range(len(c)):
            x = int(c[d])
            if x > cap:
                raise MemoryError(kernel_gpu.OUT_OF_MEMORY)
            if acc + x > cap:
                runs.append((d0, d, acc, below))
                below += acc
                d0, acc = d, 0
            acc += x
        if acc:
            runs.append((d0, len(c), acc, below))
        plans.append(runs)
    return plans


def score_grids(layout, A, B, lig, rec, threads, order=None):
    """Score many grids by sweeps of the layout's chunks; sender and receiver cell x grid arrays (as kernel_gpu.score_grids_gpu):
    bucket ranking, or fine-bucket passes in memory mode with Λ's chunks in host memory"""
    store = store_of(layout)
    G = len(lig)
    n = layout.n
    out = (np.empty((n, G)), np.empty((n, G)))
    for b0 in range(0, G, GRIDS):
        b1 = min(b0 + GRIDS, G)
        res = on_gpu(store, lambda: score_batch(store, layout, A, B, lig[b0:b1], rec[b0:b1], threads, order))
        for q in range(len(out)):
            out[q][:, b0:b1] = res[q]

    return out


def score_batch(store, layout, A, B, lig, rec, threads, order):
    """The sender and receiver scores (cell x grid, host) of one batch of grids"""
    Gb = len(lig)
    n = layout.n
    sums = cp.zeros((Gb, 4, n), dtype=cp.uint64)
    batch = GridBatch(store, layout, A, B, lig, rec, threads)
    rsum = cp.zeros((Gb, n), dtype=cp.uint64)
    csum = cp.zeros((Gb, n), dtype=cp.uint64)
    if store.lam:
        if store.resident:
            Ks = cp.asarray(rank_buckets(store, batch, rsum, csum))
        else:
            Ks = cp.asarray(np.concatenate([rank_fine(store, batch.subset(g), rsum[g:g + 1], csum[g:g + 1]) for g in range(Gb)]))
        per_cell = cp.asarray((np.repeat(layout.sizes, layout.sizes) - 1).astype(np.uint64))
        sums[:, 1] = per_cell
        sums[:, 3] = per_cell
    else:
        rcnt = cp.zeros((Gb, n), dtype=cp.uint64)
        ccnt = cp.zeros((Gb, n), dtype=cp.uint64)
        Ks = cp.asarray(rank_buckets(store, batch, rsum, csum, rcnt, ccnt))
        sums[:, 1] = rcnt
        sums[:, 3] = ccnt
        del rcnt, ccnt
    sums[:, 0] = rsum
    sums[:, 2] = csum
    del rsum, csum, batch

    return kernel_gpu.finish(layout, "finish_scores", (sums, Ks), 2, Gb, order)


FINE_TARGET = 16


def fine_split(cnt, shifts, d0, d1):
    """Each bucket of [d0, d1) cut into 2^k fine buckets by its key bits (about FINE_TARGET keys each, at most 2^32 keys so a key's
    low 32 bits order it within its fine bucket; the catch-alls whole): each bucket's first fine bucket (int64, from 0) and k (uint8),
    and the number of fine buckets"""
    c = cnt[d0:d1].astype(np.float64)
    k = np.ceil(np.log2(np.maximum(c / FINE_TARGET, 1.0))).astype(np.int64)
    k = np.maximum(k, shifts[d0:d1] - 32)
    k = np.minimum(k, shifts[d0:d1])
    nb = len(cnt) - 2
    d = np.arange(d0, d1)
    k[(d == 0) | (d == nb + 1)] = 0
    start = np.concatenate([[0], np.cumsum(np.int64(1) << k)])

    return start[:-1], k.astype(np.uint8), int(start[-1])


FINE_PER_BUCKET = 20


def bucket_counts(store, batch):
    """Each grid's bucket counts (G x MM_STRIDE int64 on the host) in memory mode: screen_count, or sweep_count when its 32-bit
    counts do not add up (a bucket of 2^32 entries or more)"""
    params, cellw = packed_cells(batch)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    cnt = cp.zeros((batch.G, MM_STRIDE), dtype=cp.uint32)
    launch_slices(store, "screen_count", batch.G, slice_args(store, batch, params, cellw) + (cnt,), table16(), 1, LANES_THREADS)
    cnts = cnt.get().astype(np.int64)
    del cnt
    if np.any(cnts.sum(axis=1) != K):
        cnts = recount(store, batch).get().astype(np.int64)

    return cnts


def rank_fine(store, batch, rsum, csum):
    """One grid's rank sums in memory mode with Λ in host memory (batch holds one grid): passes over runs of buckets 1 .. nb (fine
    buckets, 32-bit keys and places: fine_count, fine_sort, fine_rank), the two catch-all buckets by an emitted pool sorted whole
    (pool_sums); returns the grid's valid keys"""
    mod = module()
    params, cellw = packed_cells(batch)
    gargs = slice_args(store, batch, params, cellw)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    cnts = bucket_counts(store, batch)
    nb = int(batch.nb[0])
    c = cnts[0, :nb + 2]
    shifts = batch.shifts(0)
    S = np.concatenate([[0], np.cumsum(c)])
    c0, c1 = int(c[0]), int(c[nb + 1])
    kall = np.zeros(nb + 2, dtype=np.int64)
    kall[1:nb + 1] = fine_split(c, shifts, 1, nb + 1)[1]
    cost = 4 * c + FINE_PER_BUCKET * (np.int64(1) << kall)
    cost[0] = cost[nb + 1] = 0
    budget = pool_capacity(store, 1)
    if _POOL:
        budget = 4 * _POOL
    runs = []
    a, acc, m, bl = 1, 0, 0, c0
    for d in range(1, nb + 1):
        if c[d] >= 2 ** 32:
            raise ValueError(TOO_MANY_TIES)
        if cost[d] > budget:
            raise MemoryError(kernel_gpu.OUT_OF_MEMORY)
        if m and (acc + cost[d] > budget or m + c[d] >= 2 ** 32):
            runs.append((a, d, m, bl))
            bl += m
            a, acc, m = d, 0, 0
        acc += int(cost[d])
        m += int(c[d])
    if m:
        runs.append((a, nb + 1, m, bl))
    if not runs and not (c0 or c1):
        return np.full(1, K, dtype=np.uint64)
    pool = cp.empty(max([m for _, _, m, _ in runs] + [1]), dtype=cp.uint32)
    dummy8 = cp.zeros(1, dtype=cp.uint8)
    dummy32 = cp.zeros(1, dtype=cp.uint32)
    dummyi = cp.zeros(1, dtype=cp.int64)
    dummy64 = cp.zeros(1, dtype=cp.uint64)

    def arrays(p):
        if p >= len(runs):
            return (dummyi, dummyi, dummy64, dummy64, dummy32, dummy8), 0, 0, 0
        a, b, m, bl = runs[p]
        st, kk, nf = fine_split(c, shifts, a, b)
        if nf >= 2 ** 32:
            raise MemoryError(kernel_gpu.OUT_OF_MEMORY)
        dev = tuple(cp.asarray(x) for x in (np.array([a], dtype=np.int64), np.array([b], dtype=np.int64), np.zeros(1, dtype=np.uint64),
                                            np.zeros(1, dtype=np.uint64), st.astype(np.uint32), kk))
        return dev, nf, m, bl

    cur, nf, m, bl = arrays(0)
    fcnt = cp.zeros(max(nf, 1), dtype=cp.uint32)
    cak = cp.empty(max(c0 + c1, 1), dtype=cp.uint64)
    cap_ = cp.empty(max(c0 + c1, 1), dtype=cp.uint64)
    cacur = cp.zeros(2, dtype=cp.uint64)
    launch_slices(store, "fine_count", 1, gargs + cur + (np.int32(0), fcnt, dummy32, dummy32, np.int32(1 if c0 + c1 else 0), cak, cap_,
                                                        cacur, np.uint64(c0)), 0, 2, LANES_THREADS)
    got = cacur.get()
    if int(got[0]) != c0 or int(got[1]) != c1:
        raise kernel_gpu.internal_error("catch-all keys collected and counted differ")
    for o, m_ca, base in ((0, c0, 0), (c0, c1, int(S[nb + 1]))):
        if m_ca == 0:
            continue
        seg = cak[o:o + m_ca]
        idx = sort_with_permutation(seg)
        mod.get_function("pool_sums")((-(-m_ca // 256),), (256,), (seg, idx, cap_[o:o + m_ca], np.int64(m_ca), np.uint64(base), rsum[0],
                                                                  csum[0]))
        del idx
    del cak, cap_
    for p in range(len(runs)):
        cp.get_default_memory_pool().free_all_blocks()
        fpos = cp.zeros(nf + 1, dtype=cp.uint32)
        cp.cumsum(fcnt[:nf], out=fpos[1:])
        if int(fpos[nf].get()) != m:
            raise kernel_gpu.internal_error("keys in the fine buckets and counted differ")
        fcur = fpos[:nf].copy()
        launch_slices(store, "fine_count", 1, gargs + cur + (np.int32(1), dummy32, fcur, pool, np.int32(0), dummy64, dummy64, dummy64,
                                                            np.uint64(0)), 0, 2, LANES_THREADS)
        del fcur
        sort_fine(fpos, nf, pool)
        last = p + 1 == len(runs)
        if last:
            nxt, nnf, nm, nbl = (dummyi, dummyi, dummy64, dummy64, dummy32, dummy8), 0, 0, 0
            nfcnt = dummy32
        else:
            nxt, nnf, nm, nbl = arrays(p + 1)
            nfcnt = cp.zeros(max(nnf, 1), dtype=cp.uint32)
        launch_slices(store, "fine_rank", 1, gargs + cur + (fpos, cp.asarray(np.array([bl], dtype=np.uint64)), cp.zeros(1, dtype=cp.uint64),
                                                            pool, rsum, csum, np.int32(0 if last else 1)) + nxt + (nfcnt,), 0, 2, LANES_THREADS)
        cur, nf, m, bl, fcnt = nxt, nnf, nm, nbl, nfcnt
    del pool

    return np.full(1, K, dtype=np.uint64)


def sort_fine(fpos, nf, pool):
    """Each fine bucket of the pool sorted in place (32-bit keys): a warp per bucket of up to 32, a CTA per bucket of up to 4096, a sort
    per bucket above"""
    mod = module()
    mid = cp.empty(nf, dtype=cp.uint32)
    big = cp.empty(nf, dtype=cp.uint32)
    nmid = cp.zeros(1, dtype=cp.uint32)
    nbig = cp.zeros(1, dtype=cp.uint32)
    mod.get_function("fine_sort_small")((-(-nf * 32 // 256),), (256,), (fpos, np.int64(nf), pool, mid, nmid, big, nbig))
    k_mid, k_big = int(nmid.get()[0]), int(nbig.get()[0])
    if k_mid:
        mod.get_function("fine_sort_mid")((k_mid,), (256,), (fpos, mid, pool))
    if k_big:
        fp = fpos.get()
        for w in big[:k_big].get().tolist():
            a, b = int(fp[w]), int(fp[w + 1])
            pool[a:b] = cp.sort(pool[a:b])


BUCKET_TARGET = 2048
BUCKET_BYTES = 34
SORT_BYTES = 32


def chunk_table(start, nb, total):
    """grid.cuh's chunk table of the buckets one level up: groups of 256 of the nb buckets (start: uint32, nb + 1), each cut in chunks of
    SPCAP entries; the table and the device count of chunks"""
    mod = kernel_gpu.module()
    nsup = -(-nb // 256)
    nch = cp.zeros(nsup + 1, dtype=cp.uint32)
    mod.get_function("chunk_counts")((-(-nsup // 256),), (256,), (start, np.int64(nb), np.int64(nsup), nch[1:]))
    nch[1:] = cp.cumsum(nch[1:])
    chunks = cp.empty(3 * (total // kernel_gpu.PCAP + nsup + 1), dtype=cp.uint32)
    mod.get_function("make_chunks")((nsup,), (128,), (start, np.int64(nb), np.int64(nsup), nch, chunks))

    return chunks, nch[nsup:], total // kernel_gpu.PCAP + nsup


def rank_buckets(store, batch, rsum, csum, rcnt=None, ccnt=None):
    """The rank sums of a batch of grids by bucket ranking per pass, one grid at a time with the whole pool: each pass emits a run of
    R's buckets (key and cell pair), cuts it into fine buckets of about BUCKET_TARGET keys, writes them in fine-bucket order by
    partitioned scatters (8 bits of the fine bucket per level), and ranks each fine bucket in one CTA (rank.cuh rank_pairs0 / 1; a
    sort for the rest). Exact mode (F) also counts each row's and column's valid keys into rcnt and ccnt (memory mode's are known:
    all but the diagonal). Returns each grid's valid keys"""
    mod = module()
    gmod = kernel_gpu.module()
    rmod, rsz = kernel_gpu.rank_module()
    for name, b in (("rank_pairs0", rsz[0]), ("rank_pairs1", rsz[1])):
        rmod.get_function(name).max_dynamic_shared_size_bytes = b
    smem_out = cp.zeros(1, dtype=cp.uint32)
    mod.get_function("pool_smem_bytes")((1,), (1,), (smem_out,))
    psmem = int(smem_out.get()[0])
    mod.get_function("pool_scatter").max_dynamic_shared_size_bytes = psmem
    Gb = batch.G
    params, cellw = packed_cells(batch)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    if not store.lam:
        c64 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(1), rcnt, ccnt))
        cnts = c64.get().astype(np.int64)
        del c64
        Ks = cnts.sum(axis=1).astype(np.uint64)
    else:
        cnts = bucket_counts(store, batch)
        Ks = np.full(Gb, K, dtype=np.uint64)
    # beside the pool: the largest bucket sorted whole (a catch-all, or a fine bucket of ties): its keys, places and permutation
    largest = max(int(cnts[g, :int(batch.nb[g]) + 2].max(initial=0)) for g in range(Gb))
    cap = min(pool_capacity(store, BUCKET_BYTES, SORT_BYTES * largest), 2 ** 32 - 1)
    plans = [plan_passes(cnts[g:g + 1, :int(batch.nb[g]) + 2], batch.nb[g:g + 1], cap)[0] for g in range(Gb)]
    size = max([m for pl in plans for _, _, m, _ in pl] + [1])
    keysA = cp.empty(size, dtype=cp.uint64)
    posA = cp.empty(size, dtype=cp.uint64)
    keysB = cp.empty(size, dtype=cp.uint64)
    posB = cp.empty(size, dtype=cp.uint64)
    lists = None
    for g in range(Gb):
        one = batch.subset(g)
        gargs = slice_args(store, one, params[g:g + 1], cellw[g:g + 1])
        targs = one.targs
        nb = int(batch.nb[g])
        shifts = batch.shifts(g)
        runs = plans[g]
        for d0, d1, m, below in runs:
            cursor = cp.zeros(1, dtype=cp.uint64)
            launch_slices(store, "bucket_emit", 1, gargs + (np.int64(d0), np.int64(d1), cursor, keysA, posA), 0, 2, LANES_THREADS)
            if int(cursor.get()[0]) != m:
                raise kernel_gpu.internal_error("keys emitted and counted differ")
            c = cnts[g, :nb + 2].astype(np.float64)
            kk = np.ceil(np.log2(np.maximum(c[d0:d1] / BUCKET_TARGET, 1.0))).astype(np.int64)
            kk = np.minimum(kk, shifts[d0:d1])
            dd = np.arange(d0, d1)
            kk[(dd == 0) | (dd == nb + 1)] = 0
            fst = np.concatenate([[0], np.cumsum(np.int64(1) << kk)])
            nf = int(fst[-1])
            if nf >= 1 << 24:
                raise MemoryError(kernel_gpu.OUT_OF_MEMORY)
            pass_args = (np.int64(d0), np.int64(d1), cp.asarray(fst[:-1].astype(np.uint32)), cp.asarray(kk.astype(np.uint8)))
            fcnt = cp.zeros(nf, dtype=cp.uint32)
            bad = cp.zeros(1, dtype=cp.uint32)
            mod.get_function("pool_fcount")((-(-m // 256),), (256,), (keysA, np.int64(m)) + targs + pass_args + (fcnt, bad))
            start = cp.zeros(nf + 1, dtype=cp.uint32)
            cp.cumsum(fcnt, out=start[1:])
            del fcnt
            if int(bad.get()[0]):
                raise kernel_gpu.internal_error("a pool key outside its ranking pass")
            levels = 1 if nf <= 256 else (2 if nf <= 1 << 16 else 3)
            src, dst = (keysA, posA), (keysB, posB)
            for lev in range(levels, 0, -1):
                shift = 8 * (lev - 1)
                nb_lev = -(-nf // (1 << shift))
                lvl = start[0:nf + 1:1 << shift]
                if lvl.size < nb_lev + 1:
                    lvl = cp.concatenate([lvl, start[nf:nf + 1]])
                lvl = cp.ascontiguousarray(lvl[:nb_lev + 1])
                cur = lvl[:nb_lev].copy()
                if lev == levels:
                    mod.get_function("pool_scatter")((-(-m // SPCAP),), (SPT,), (np.int32(0), np.int32(shift), src[0], src[1], np.int64(m),
                                                                                  dummy_u32(), dummy_u32()) + targs + pass_args
                                                     + (cur, dst[0], dst[1]), shared_mem=psmem)
                else:
                    chunks, nch, nmax = chunk_table(lvl, nb_lev, m)
                    mod.get_function("pool_scatter")((max(1, nmax),), (SPT,), (np.int32(1), np.int32(shift), src[0], src[1], np.int64(m), chunks,
                                                                                nch) + targs + pass_args + (cur, dst[0], dst[1]),
                                                     shared_mem=psmem)
                src, dst = dst, src
            sk, sp = src
            if lists is None or lists.size < 3 * (nf + 2):
                lists = cp.empty(3 * (nf + 2), dtype=cp.uint32)
                wide = cp.empty(nf + 2, dtype=cp.uint32)
            nl = cp.zeros(5, dtype=cp.uint32)
            gmod.get_function("classify_buckets")((-(-nf // 256),), (256,), (start, np.int64(nf), np.int64(kernel_gpu.CAP0),
                                                                            np.int64(kernel_gpu.CAP1), lists, nl))
            args = (nl, start, sk, sp, rsum[g], csum[g], wide, nl[3:], np.uint64(below))
            n01 = nl[:2].get()
            if n01[0]:
                rmod.get_function("rank_pairs0")((int(n01[0]),), (256,), (lists[:nf],) + args, shared_mem=rsz[0])
            if n01[1]:
                rmod.get_function("rank_pairs1")((int(n01[1]),), (512,), (lists[nf:2 * nf],) + args, shared_mem=rsz[1])
            nlh = nl.get()
            rest = []
            if nlh[2]:
                rest.append(lists[2 * nf:2 * nf + int(nlh[2])])
            if nlh[3]:
                rest.append(wide[:int(nlh[3])])
            if rest:
                st = start.get()
                for d in cp.concatenate(rest).get().tolist():
                    b0, b1 = int(st[d]), int(st[d + 1])
                    seg = sk[b0:b1].copy()
                    idx = sort_with_permutation(seg)
                    mod.get_function("pool_sums")((-(-(b1 - b0) // 256),), (256,), (seg, idx, sp[b0:b1], np.int64(b1 - b0),
                                                                                    np.uint64(below + b0), rsum[g], csum[g]))
    del keysA, posA, keysB, posB

    return Ks


SPT = 256
SPCAP = 2048
_dummy = {}


def dummy_u32():
    if "u32" not in _dummy:
        _dummy["u32"] = cp.zeros(1, dtype=cp.uint32)
    return _dummy["u32"]


def store_of(layout):
    """The layout's sweep store, made on first use from its influence matrix (layout.inf_mat)"""
    if getattr(layout, "sweep", None) is None:
        layout.sweep = Store(layout.inf_mat, layout, layout.lam)
    return layout.sweep
