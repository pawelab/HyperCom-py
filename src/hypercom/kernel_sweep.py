"""Grid kernels on the GPU for layouts larger than the card: the shared values in chunks, swept once per batch of grids

The values every grid of a layout reads, F's within-sample blocks (exact kernels) or Λ's tiles (memory mode), are made on the GPU from
the woodbury factors in chunks (hypercom-core gpu/sweep.cuh: fill_panel, lambda_chunk; the arithmetic of grid.cuh's builds, so the same
values): a panel of whole columns of one block (F), or a run of whole tile columns of one block (Λ, each chunk with its own base). The
chunks stay on the GPU when they fit, else in pinned host memory, copied in while the chunk before is worked on. A sweep visits every
chunk once and runs a batch of grids over each region of it (the region in shared memory), so a batch reads the values once.

Screening (screen_grids): R's bucket table of each grid from R's key sample (the sampled entries' values gathered once per layout), a
count sweep, the buckets' starts, a bounds sweep: the bounds of screen_cpu bit for bit.

Exact ranks (score_grids): a count sweep (buckets and each row's and column's valid entries), then key-range passes: each pass sweeps
the chunks and keeps the keys of a run of buckets of some grids in a pool (key and cell pair), each grid's part sorted on the GPU, and
each key's min rank - 1 (the valid keys of the buckets below plus its place in the part) added to its row and column. The same integer
sums as the other kernels at any number of passes.
"""
import os

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

from hypercom import buckets
from hypercom import kernel_gpu

STR = 128
STC = 32
MM_STRIDE = 65536
CHUNK_BYTES = 256 << 20
TILE_BYTES = 384
LAM_MARGIN = 1 << 20
LAM_UNSET = np.iinfo(np.int64).min
GRIDS = 128
BATCH = 256
MIN_ROOM = 2 << 30
NBUF = 2
POOL_BYTES = 48
RESERVE = 1 << 30

SOURCE = kernel_gpu.read_cuda("sweep.cuh")
_module = None


def module():
    global _module
    if _module is None:
        div = "-DINTDIV=0" if os.environ.get("HYPERCOM_GPU_DIV", "") == "fp64" else "-DINTDIV=1"
        fast = "-DFKEY_FAST=0" if os.environ.get("HYPERCOM_GPU_FKEY", "") == "exact" else "-DFKEY_FAST=1"
        _module = cp.RawModule(code=SOURCE, options=kernel_gpu.nvrtc_options(div, fast))
        for name in ("sweep_count_l", "sweep_count_f", "sweep_bounds_l", "sweep_bounds_f", "sweep_emit_l", "sweep_emit_f"):
            _module.get_function(name).max_dynamic_shared_size_bytes = STR * STC * 8
    return _module


def chunk_bytes():
    return int(os.environ.get("HYPERCOM_GPU_CHUNK", CHUNK_BYTES))


def wanted():
    """Whether layouts that fit the GPU still take the sweep kernels (HYPERCOM_GPU_SWEEP=1, for tests)"""
    return os.environ.get("HYPERCOM_GPU_SWEEP", "") == "1"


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
            while J1 < T and TILE_BYTES * (J1 + 1) * (J1 + 2) // 2 - TILE_BYTES * J0 * (J0 + 1) // 2 <= target:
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
        import cupyx
        self.lam = lam is not None
        self.layout = layout
        self.chunks, size = plan_chunks(layout, self.lam)
        dtype = np.uint16 if self.lam else np.float64
        itemsize = np.dtype(dtype).itemsize
        self.nbytes = size * itemsize
        f = kernel_gpu.gpu_factors(inf_mat)
        keep = os.environ.get("HYPERCOM_GPU_SWEEP_HOST", "") != "1"
        self.resident = keep and self.nbytes + RESERVE + max_chunk(self.chunks) * itemsize * 4 <= kernel_gpu.gpu_budget()
        self.pinned = False
        if self.resident:
            self.data = cp.empty(size, dtype=dtype)
        else:
            self.data, self.pinned = host_array(size, dtype)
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
            if int(bad.get()[0]):
                raise ValueError("memory mode: cells of one sample are not connected in the hypergraph (influence 0); use the exact "
                                 "kernels (give more memory)")
            lo, hi = (int(x) for x in mm.get())
            if lo > hi:
                lo = hi = 0
            ch.cbase = lo - LAM_MARGIN
            if (hi + LAM_MARGIN - ch.cbase) >> 48:
                raise ValueError("memory mode: the influence values of a sample span too wide a range for its 48-bit keys; use the exact "
                                 "kernels (give more memory)")
            out = self.data[ch.off:ch.off + ch.size] if self.resident else words[:ch.size]
            mod.get_function("lambda_chunk_write")((-(-n6 // 256),), (256,), (t, np.int64(n6), np.int64(ch.cbase), out, wide))
            if not self.resident:
                out.get(out=self.data[ch.off:ch.off + ch.size])
        if int(wide.get()[0]):
            raise RuntimeError("memory mode: an entry of lambda left its chunk's 48-bit range")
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
                lo_i = np.minimum(ii, jj)
                hi_j = np.maximum(ii, jj)
                swap = (ii >> 3) > (jj >> 3)
                ti = np.where(swap, jj, ii)
                tj = np.where(swap, ii, jj)
                del lo_i, hi_j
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
        nbuf = int(os.environ.get("HYPERCOM_GPU_NBUF", NBUF))
        if not hasattr(self, "bufs") or len(self.bufs) != nbuf:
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


def host_array(size, dtype):
    """The store's host memory: pinned (copied to the GPU at full speed while it works), or, when the system cannot pin that much
    (or HYPERCOM_GPU_PAGEABLE=1), ordinary memory with a message (copies about a third as fast); and whether it is pinned"""
    import cupyx
    if os.environ.get("HYPERCOM_GPU_PAGEABLE", "") != "1":
        try:
            return cupyx.empty_pinned(size, dtype=dtype), True
        except (cp.cuda.runtime.CUDARuntimeError, MemoryError, OSError):
            pass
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
S4_THREADS = 4 * STR


def s4_smem():
    """screen4_count's table: 32-bit counters (kernel_gpu.table_bytes)"""
    return kernel_gpu.table_bytes(4 * MM_STRIDE)


def s5_smem():
    """screen5_count's table: 16-bit counters in pairs"""
    return kernel_gpu.table_bytes(2 * MM_STRIDE)


def slice_default():
    """Slice bytes: half the card's L2 cache (24 MB on the RTX 5070 Ti's 48 MB, as tuned; 25 MB on an H100's 50 MB), SLICE_BYTES when
    the card does not say"""
    l2 = int(kernel_gpu.device()["l2"]) or 2 * SLICE_BYTES

    return max(1 << 20, l2 // 2)


def launch_slices(store, name, G, args, smem=0, per_sm=1, threads=S4_THREADS):
    """One-grid-per-CTA sweep kernel name (_l or _f by the store) over every chunk in slices of about SLICE_BYTES (regions in a row,
    so a slice stays in the L2 cache while the batch's grids read it): G x k CTAs per slice, k CTAs per grid (at least per_sm CTAs per
    multiprocessor)"""
    fn = module().get_function(name + ("_l" if store.lam else "_f"))
    itemsize = store.data.dtype.itemsize
    if smem:
        fn.max_dynamic_shared_size_bytes = smem
    if smem == 0 and threads == 8 * STR:
        fn.preferred_shared_memory_carveout = 0
    k = max(1, -(-per_sm * kernel_gpu.device()["sms"] // G))
    slice_bytes = int(os.environ.get("HYPERCOM_GPU_SLICE", 0)) or slice_default()

    def launch(ch, values):
        if not ch.nreg:
            return
        per = max(1, int(slice_bytes * ch.nreg // max(1, itemsize * ch.size)))
        for r0 in range(0, ch.nreg, per):
            fn((G * k,), (threads,), chunk_args(store, ch, values) + (np.int64(r0), np.int64(min(per, ch.nreg - r0)), np.int32(k)) + args,
               shared_mem=smem)

    store.sweep(launch)


def screen_batch(store, batch, rows, col3, total):
    """Screen one batch: 32-bit counts with a packed table (sweep_count32; a grid whose counts wrapped is counted again in 64 bits),
    the starts as pairs, the bounds sweep (sweep_bounds2)"""
    Gb = batch.G
    params, cb, cs = batch.targs
    tick(None)
    cellw = (cs.astype(cp.uint32) << 16) | cb.astype(cp.uint32)
    cnt = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
    valid = cp.zeros(Gb, dtype=cp.uint64)
    tick("s_setup")
    version = os.environ.get("HYPERCOM_GPU_SCREEN", "6")
    lam3 = store.lam and version in ("3", "4", "5", "6")
    f6 = not store.lam and version in ("5", "6") and store.layout.total < 1 << 40
    if f6:
        gargs = (np.int32(Gb), np.int64(batch.n), batch.a, batch.b, batch.net, params, cellw)
        launch_slices(store, "screen5_count", Gb, gargs + (cnt, valid), s5_smem(), 1, 8 * STR)
    elif lam3:
        lay = store.layout
        if lay.total >= 1 << 40:
            raise ValueError("sweep screening: 2^40 or more within-sample entries")
        sizes = lay.sizes.astype(np.int64)
        valid.fill(int((sizes * (sizes - 1)).sum()))
        gargs = (np.int32(Gb), np.int64(batch.n), batch.c1, batch.c2, batch.sgn, params, cellw)
        if version in ("5", "6"):
            launch_slices(store, "screen5_count", Gb, gargs + (cnt,), s5_smem(), 1, 8 * STR)
        elif version == "4":
            launch_slices(store, "screen4_count", Gb, gargs + (cnt,), s4_smem(), 1)
        else:
            launch_plain(store, "screen_count", gargs + (cnt,))
    else:
        launch_plain(store, "sweep_count32", batch.args + (params, cellw, cnt, valid))
    tick("s_count")
    start = cp.zeros((Gb, MM_STRIDE + 1), dtype=cp.uint64)
    cp.cumsum(cnt.astype(cp.uint64), axis=1, out=start[:, 1:])
    del cnt
    bad = np.flatnonzero(start[:, MM_STRIDE].get() != valid.get())
    tick("s_scan")
    if len(bad) and lam3:
        STATS["recount"] = STATS.get("recount", 0) + len(bad)
        c32 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
        launch_slices(store, "screen4_count", Gb, gargs + (c32,), s4_smem(), 1)
        cp.cumsum(c32.astype(cp.uint64), axis=1, out=start[:, 1:])
        del c32
        bad = np.flatnonzero(start[:, MM_STRIDE].get() != valid.get())
    if len(bad):
        STATS["recount64"] = STATS.get("recount64", 0) + len(bad)
        c64 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        dummy = cp.zeros(1, dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(0), dummy, dummy))
        cp.cumsum(c64, axis=1, out=start[:, 1:])
        del c64
    if f6:
        wide = cp.zeros(1, dtype=cp.uint32)
        sbase = cp.empty((Gb, MM_STRIDE // 256 + 1), dtype=cp.uint64)
        soff = cp.empty((Gb, MM_STRIDE + 1), dtype=cp.uint32)
        module().get_function("split_starts")((-(-Gb * (MM_STRIDE + 1) // 256),), (256,), (start, np.int64(Gb), sbase, soff, wide))
        if int(wide.get()[0]) == 0:
            launch_slices(store, "screen6_bounds", Gb, gargs + (sbase, soff, rows, col3), 0, 1, 8 * STR)
            total[...] = start[:, MM_STRIDE]
            tick("s_bounds")
            return
        del sbase, soff
    S2 = cp.empty((Gb, MM_STRIDE, 2), dtype=cp.uint64)
    module().get_function("pair_starts")((-(-Gb * MM_STRIDE // 256),), (256,), (start, np.int64(Gb), S2))
    tick("s_pairs")
    if lam3:
        wide = cp.zeros(1, dtype=cp.uint32)
        if version == "6":
            sbase = cp.empty((Gb, MM_STRIDE // 256 + 1), dtype=cp.uint64)
            soff = cp.empty((Gb, MM_STRIDE + 1), dtype=cp.uint32)
            module().get_function("split_starts")((-(-Gb * (MM_STRIDE + 1) // 256),), (256,), (start, np.int64(Gb), sbase, soff, wide))
        if version == "6" and int(wide.get()[0]) == 0:
            launch_slices(store, "screen6_bounds", Gb, gargs + (sbase, soff, rows, col3), 0, 1, 8 * STR)
        elif version in ("4", "5", "6"):
            launch_slices(store, "screen4_bounds", Gb, gargs + (S2, rows, col3), 0, 3)
        else:
            launch_plain(store, "screen_bounds", gargs + (S2, rows, col3))
        per_cell = cp.asarray(np.repeat(sizes, sizes).astype(np.uint64))
        rows[:, 2, :] = per_cell - 1
        col3.reshape(Gb, -1, 3)[:, :, 2] = 1
    else:
        launch_plain(store, "sweep_bounds2", batch.args + (params, cellw, S2, rows, col3))
    total[...] = start[:, MM_STRIDE]
    tick("s_bounds")


def screen_grids(layout, A, B, lig, rec, threads, order=None):
    """Bound the sender and receiver scores of many grids by sweeps of the layout's chunks; four cell x grid arrays (as
    kernel_gpu.screen_grids_gpu)"""
    names = ["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"]
    store = store_of(layout)
    G = len(lig)
    n = layout.n
    if G == 0:
        return {nm: np.empty((n, 0)) for nm in names}
    rows = cp.zeros((G, 3, n), dtype=cp.uint64)
    col3 = cp.zeros((G, 3 * n), dtype=cp.uint64)
    total = cp.zeros(G, dtype=cp.uint64)
    for b0 in range(0, G, GRIDS):
        b1 = min(b0 + GRIDS, G)
        batch = GridBatch(store, layout, A, B, lig[b0:b1], rec[b0:b1], threads)
        if os.environ.get("HYPERCOM_GPU_SCREEN", "2") == "2":
            screen_batch(store, batch, rows[b0:b1], col3[b0:b1], total[b0:b1])
            del batch
            continue
        cnt = cp.zeros((b1 - b0, MM_STRIDE), dtype=cp.uint64)
        dummy = cp.zeros(1, dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (cnt, np.int32(0), dummy, dummy))
        start = cp.zeros((b1 - b0, MM_STRIDE + 1), dtype=cp.uint64)
        cp.cumsum(cnt, axis=1, out=start[:, 1:])
        del cnt
        launch_sweep(store, "sweep_bounds", batch, (start, rows[b0:b1], col3[b0:b1]))
        total[b0:b1] = start[:, MM_STRIDE]
        del start, batch
    return dict(zip(names, kernel_gpu.finish(layout, "finish_bounds", (rows, col3, total, cp.asarray(layout.sizes),
                                                                         cp.asarray(layout.row_sample)), 4, G, order)))


def pool_capacity(store, per_entry=POOL_BYTES):
    """Pool entries that fit beside the store (when on the GPU) and the sweeps' buffers"""
    import gc
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    free = room() - RESERVE
    if not store.resident:
        free -= int(os.environ.get("HYPERCOM_GPU_NBUF", NBUF)) * store.max_size * store.data.dtype.itemsize
    forced = int(os.environ.get("HYPERCOM_GPU_POOL", 0))
    cap = forced or free // per_entry
    if not forced and cap < 1 << 20:
        raise MemoryError("the GPU has too little memory left for the ranking pool")
    return int(cap)


def room():
    """Bytes the GPU can still give: its free memory and the pool's free blocks, within MEMORY_FRACTION of the card less what the pool
    holds"""
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    pool.set_limit(fraction=kernel_gpu.MEMORY_FRACTION)

    return int(min(free + pool.free_bytes(), kernel_gpu.MEMORY_FRACTION * total - pool.used_bytes()))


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
                raise MemoryError(f"a bucket of {x} keys is larger than the GPU's ranking pool ({cap} keys)")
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
    """Score many grids by sweeps of the layout's chunks; sender and receiver cell x grid arrays (as kernel_gpu.score_grids_gpu)"""
    store = store_of(layout)
    G = len(lig)
    n = layout.n
    sums = cp.zeros((G, 4, n), dtype=cp.uint64)
    Ks = cp.zeros(G, dtype=cp.uint64)
    mod = module()
    for b0 in range(0, G, GRIDS):
        b1 = min(b0 + GRIDS, G)
        Gb = b1 - b0
        batch = GridBatch(store, layout, A, B, lig[b0:b1], rec[b0:b1], threads)
        method = os.environ.get("HYPERCOM_GPU_PASS", "auto")
        if method == "auto":
            method = "brank" if store.resident or not store.lam else "fine4"
        if not store.lam and method == "brank":
            rsum = cp.zeros((Gb, n), dtype=cp.uint64)
            csum = cp.zeros((Gb, n), dtype=cp.uint64)
            rcnt = cp.zeros((Gb, n), dtype=cp.uint64)
            ccnt = cp.zeros((Gb, n), dtype=cp.uint64)
            Ks[b0:b1] = cp.asarray(rank_brank(store, batch, rsum, csum, rcnt, ccnt))
            sums[b0:b1, 0] = rsum
            sums[b0:b1, 1] = rcnt
            sums[b0:b1, 2] = csum
            sums[b0:b1, 3] = ccnt
            del rsum, csum, rcnt, ccnt, batch
            continue
        if store.lam and method in ("fine3", "fine4", "brank"):
            rsum = cp.zeros((Gb, n), dtype=cp.uint64)
            csum = cp.zeros((Gb, n), dtype=cp.uint64)
            if method == "brank":
                Ks[b0:b1] = cp.asarray(rank_brank(store, batch, rsum, csum))
            else:
                fn = rank_fine4 if method == "fine4" else rank_fine3
                for g in range(Gb):
                    one = batch.subset(g)
                    Ks[b0 + g:b0 + g + 1] = cp.asarray(fn(store, one, rsum[g:g + 1], csum[g:g + 1]))
            per_cell = cp.asarray((np.repeat(layout.sizes, layout.sizes) - 1).astype(np.uint64))
            sums[b0:b1, 0] = rsum
            sums[b0:b1, 2] = csum
            sums[b0:b1, 1] = per_cell
            sums[b0:b1, 3] = per_cell
            del rsum, csum, batch
            continue
        cnt = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        rcnt = cp.zeros((Gb, n), dtype=cp.uint64)
        ccnt = cp.zeros((Gb, n), dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (cnt, np.int32(1), rcnt, ccnt))
        sums[b0:b1, 1] = rcnt
        sums[b0:b1, 3] = ccnt
        del rcnt, ccnt
        cnt_h = cnt.get()
        del cnt
        Ks[b0:b1] = cp.asarray(cnt_h.sum(axis=1, dtype=np.uint64))
        rsum = cp.zeros((Gb, n), dtype=cp.uint64)
        csum = cp.zeros((Gb, n), dtype=cp.uint64)
        if os.environ.get("HYPERCOM_GPU_PASS", "fine") == "fine":
            for g in range(Gb):
                rank_fine(store, batch, g, cnt_h[g], rsum[g], csum[g])
            sums[b0:b1, 0] = rsum
            sums[b0:b1, 2] = csum
            del rsum, csum, batch
            continue
        cap = pool_capacity(store)
        plans = plan_passes(cnt_h, batch.nb, cap)
        nxt = [0] * Gb
        pkeys = cp.empty(cap, dtype=cp.uint64)
        ppos = cp.empty(cap, dtype=cp.uint64)
        while any(nxt[g] < len(plans[g]) for g in range(Gb)):
            d0 = np.zeros(Gb, dtype=np.int64)
            d1 = np.zeros(Gb, dtype=np.int64)
            off = np.zeros(Gb, dtype=np.uint64)
            used = 0
            items = []
            for g in range(Gb):
                if nxt[g] < len(plans[g]) and used + plans[g][nxt[g]][2] <= cap:
                    a, b, m, below = plans[g][nxt[g]]
                    d0[g], d1[g], off[g] = a, b, used
                    items.append((g, used, m, below))
                    used += m
                    nxt[g] += 1
            cursor = cp.zeros(Gb, dtype=cp.uint64)
            launch_sweep(store, "sweep_emit", batch, (cp.asarray(d0), cp.asarray(d1), cp.asarray(off), cursor, pkeys, ppos))
            got = cursor.get()
            for g, o, m, below in items:
                if int(got[g]) != m:
                    raise RuntimeError(f"ranking pass: grid {b0 + g} gave {int(got[g])} keys, {m} counted")
                seg = pkeys[o:o + m]
                cp.get_default_memory_pool().free_all_blocks()
                idx = kernel_gpu.permutation_sort(seg)
                if idx is None:
                    idx = cp.argsort(seg).astype(cp.uint64)
                    seg[...] = seg[idx]
                mod.get_function("pool_sums")((-(-m // 256),), (256,), (seg, idx, ppos[o:o + m], np.int64(m), np.uint64(below), rsum[g],
                                                                       csum[g]))
                del idx
        sums[b0:b1, 0] = rsum
        sums[b0:b1, 2] = csum
        del pkeys, ppos, rsum, csum, batch
    return tuple(kernel_gpu.finish(layout, "finish_scores", (sums, Ks), 2, G, order))


FINE_TARGET = 16
FINE_BYTES = 14
STATS = {"passes": 0, "fine_mid": 0, "fine_big": 0, "sweeps": 0}
TIMING = os.environ.get("HYPERCOM_GPU_TIMING", "") == "1"
_tick = [0.0]


def tick(name):
    """With HYPERCOM_GPU_TIMING=1, add the seconds since the last tick to STATS[name] (the GPU synchronized first)"""
    if not TIMING:
        return
    import time
    cp.cuda.Device().synchronize()
    now = time.perf_counter()
    if name is not None:
        STATS[name] = STATS.get(name, 0.0) + now - _tick[0]
    _tick[0] = now


def fine_pass(cnt, shifts, d0, d1):
    """A pass's fine buckets: each bucket d of [d0, d1) cut into 2^k by its key bits (about FINE_TARGET keys each, at most its width;
    the catch-alls whole); the first fine bucket of each (uint32) and k (uint8), on the GPU, and their number"""
    c = cnt[d0:d1].astype(np.float64)
    k = np.ceil(np.log2(np.maximum(c / FINE_TARGET, 1.0))).astype(np.int64)
    k = np.minimum(k, shifts[d0:d1])
    nb = len(cnt) - 2
    d = np.arange(d0, d1)
    k[(d == 0) | (d == nb + 1)] = 0
    start = np.concatenate([[0], np.cumsum(np.int64(1) << k)])
    if start[-1] >= 2 ** 32:
        raise MemoryError("too many fine buckets in one ranking pass")

    return cp.asarray(start[:-1].astype(np.uint32)), cp.asarray(k.astype(np.uint8)), int(start[-1])


def rank_fine(store, batch, g, cnt, rsum, csum):
    """Grid g's rank sums (rsum, csum, added) by passes over runs of buckets, without positions: each pass counts its keys into fine
    buckets, places them, sorts each fine bucket and finds each key's place again in a rank sweep (that also counts the next pass)"""
    mod = module()
    suffix = "_l" if store.lam else "_f"
    smem = STR * STC * 8
    gargs, targs = batch.one(g)
    nb = int(batch.nb[g])
    cnt = cnt[:nb + 2]
    shifts = batch.shifts(g)
    cap = pool_capacity(store, FINE_BYTES)
    runs = plan_passes(cnt[None, :], np.array([nb]), cap)[0]
    if not runs:
        return
    pool = cp.empty(max(m for _, _, m, _ in runs), dtype=cp.uint64)
    dummy8 = cp.zeros(1, dtype=cp.uint8)
    dummy32 = cp.zeros(1, dtype=cp.uint32)
    dummy64 = cp.zeros(1, dtype=cp.uint64)

    def sweep(name, extra):
        fn = mod.get_function(name + suffix)
        STATS["sweeps"] += 1

        def launch(ch, values):
            if ch.nreg:
                fn((ch.nreg,), (STR,), chunk_args(store, ch, values) + gargs + targs + extra, shared_mem=smem)

        store.sweep(launch)

    tick(None)
    fs, fk, nf = fine_pass(cnt, shifts, runs[0][0], runs[0][1])
    fcnt = cp.zeros(nf, dtype=cp.uint32)
    sweep("fine_count", (np.int64(runs[0][0]), np.int64(runs[0][1]), fs, fk, np.int32(0), fcnt, dummy64, dummy64))
    tick("t_count")
    for p, (d0, d1, m, below) in enumerate(runs):
        STATS["passes"] += 1
        fpos = cp.zeros(nf + 1, dtype=cp.uint64)
        cp.cumsum(fcnt, out=fpos[1:])
        if int(fpos[nf].get()) != m:
            raise RuntimeError(f"ranking pass: {int(fpos[nf].get())} keys in the fine buckets, {m} counted")
        del fcnt
        fcur = fpos[:nf].copy()
        tick("t_scan")
        sweep("fine_count", (np.int64(d0), np.int64(d1), fs, fk, np.int32(1), dummy32, fcur, pool))
        del fcur
        tick("t_place")
        sort_fine(fpos, nf, pool)
        tick("t_sort")
        last = p + 1 == len(runs)
        if last:
            ns, nk, nnf = dummy32, dummy8, 0
            nd0 = nd1 = 0
            nfcnt = dummy32
        else:
            nd0, nd1 = runs[p + 1][0], runs[p + 1][1]
            ns, nk, nnf = fine_pass(cnt, shifts, nd0, nd1)
            nfcnt = cp.zeros(nnf, dtype=cp.uint32)
        sweep("fine_rank", (np.int32(1), np.int64(d0), np.int64(d1), fs, fk, fpos, np.uint64(below), pool, rsum, csum, np.int32(0 if last else 1),
                            np.int64(nd0), np.int64(nd1), ns, nk, nfcnt))
        tick("t_rank")
        fs, fk, nf, fcnt = ns, nk, nnf, nfcnt
    del pool


def fine_split(cnt, shifts, d0, d1, narrow=False):
    """fine_pass on the host: each bucket's first fine bucket (int64, from 0) and bits (uint8), and the number of fine buckets; narrow:
    fine buckets of at most 2^32 keys (fine4's 32-bit keys)"""
    c = cnt[d0:d1].astype(np.float64)
    k = np.ceil(np.log2(np.maximum(c / FINE_TARGET, 1.0))).astype(np.int64)
    if narrow:
        k = np.maximum(k, shifts[d0:d1] - 32)
    k = np.minimum(k, shifts[d0:d1])
    nb = len(cnt) - 2
    d = np.arange(d0, d1)
    k[(d == 0) | (d == nb + 1)] = 0
    start = np.concatenate([[0], np.cumsum(np.int64(1) << k)])

    return start[:-1], k.astype(np.uint8), int(start[-1])


FINE4_BYTES = 8
FINE4_PER_BUCKET = 20


def rank_fine4(store, batch, rsum, csum):
    """One grid's rank sums (memory mode; batch holds one grid) by narrow passes (fine4: 32-bit keys and places) over buckets 1 .. nb,
    and the two catch-all buckets by an emitted pool sorted whole (sweep_emit, pool_sums); returns the grid's valid keys"""
    mod = module()
    params, cb, cs = batch.targs
    cellw = (cs.astype(cp.uint32) << 16) | cb.astype(cp.uint32)
    gargs = (np.int32(1), np.int64(batch.n), batch.c1, batch.c2, batch.sgn, params, cellw)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    tick(None)
    cnt = cp.zeros((1, MM_STRIDE), dtype=cp.uint32)
    launch_slices(store, "screen5_count", 1, gargs + (cnt,), s5_smem(), 1, 8 * STR)
    cnts = cnt.get().astype(np.int64)
    del cnt
    if int(cnts.sum()) != K:
        STATS["recount"] = STATS.get("recount", 0) + 1
        c64 = cp.zeros((1, MM_STRIDE), dtype=cp.uint64)
        dummy = cp.zeros(1, dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(0), dummy, dummy))
        cnts = c64.get().astype(np.int64)
        del c64
    tick("t_count")
    nb = int(batch.nb[0])
    c = cnts[0, :nb + 2]
    shifts = batch.shifts(0)
    S = np.concatenate([[0], np.cumsum(c)])
    c0, c1 = int(c[0]), int(c[nb + 1])
    kall = np.zeros(nb + 2, dtype=np.int64)
    kall[1:nb + 1] = fine_split(c, shifts, 1, nb + 1, narrow=True)[1]
    cost = 4 * c + FINE4_PER_BUCKET * (np.int64(1) << kall)
    cost[0] = cost[nb + 1] = 0
    budget = pool_capacity(store, 1)
    forced = int(os.environ.get("HYPERCOM_GPU_POOL", 0))
    if forced:
        budget = 4 * forced
    runs = []
    a, acc, m, bl = 1, 0, 0, c0
    for d in range(1, nb + 1):
        if cost[d] > budget:
            raise MemoryError(f"a bucket of {int(c[d])} keys needs more GPU memory than is left for ranking")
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
        st, kk, nf = fine_split(c, shifts, a, b, narrow=True)
        if nf >= 2 ** 32:
            raise MemoryError("too many fine buckets in one ranking pass")
        dev = tuple(cp.asarray(x) for x in (np.array([a], dtype=np.int64), np.array([b], dtype=np.int64), np.zeros(1, dtype=np.uint64),
                                            np.zeros(1, dtype=np.uint64), st.astype(np.uint32), kk))
        return dev, nf, m, bl

    cur, nf, m, bl = arrays(0)
    fcnt = cp.zeros(max(nf, 1), dtype=cp.uint32)
    cak = cp.empty(max(c0 + c1, 1), dtype=cp.uint64)
    cap_ = cp.empty(max(c0 + c1, 1), dtype=cp.uint64)
    cacur = cp.zeros(2, dtype=cp.uint64)
    launch_slices(store, "fine4_count", 1, gargs + cur + (np.int32(0), fcnt, dummy32, dummy32, np.int32(1 if c0 + c1 else 0), cak, cap_,
                                                         cacur, np.uint64(c0)), 0, 2, 8 * STR)
    got = cacur.get()
    if int(got[0]) != c0 or int(got[1]) != c1:
        raise RuntimeError(f"catch-all keys: {got.tolist()} collected, {[c0, c1]} counted")
    for o, m_ca, base in ((0, c0, 0), (c0, c1, int(S[nb + 1]))):
        if m_ca == 0:
            continue
        STATS["catchall"] = STATS.get("catchall", 0) + 1
        seg = cak[o:o + m_ca]
        idx = kernel_gpu.permutation_sort(seg)
        mod.get_function("pool_sums")((-(-m_ca // 256),), (256,), (seg, idx, cap_[o:o + m_ca], np.int64(m_ca), np.uint64(base), rsum[0],
                                                                  csum[0]))
        del idx
    del cak, cap_
    tick("t_count")
    for p in range(len(runs)):
        STATS["passes"] += 1
        cp.get_default_memory_pool().free_all_blocks()
        fpos = cp.zeros(nf + 1, dtype=cp.uint32)
        cp.cumsum(fcnt[:nf], out=fpos[1:])
        if int(fpos[nf].get()) != m:
            raise RuntimeError(f"ranking pass {p}: {int(fpos[nf].get())} keys in the fine buckets, {m} counted")
        del fcnt
        fcur = fpos[:nf].copy()
        tick("t_scan")
        launch_slices(store, "fine4_count", 1, gargs + cur + (np.int32(1), dummy32, fcur, pool, np.int32(0), dummy64, dummy64, dummy64,
                                                             np.uint64(0)), 0, 2, 8 * STR)
        del fcur
        tick("t_place")
        sort_fine4(fpos, nf, pool)
        tick("t_sort")
        last = p + 1 == len(runs)
        if last:
            nxt, nnf, nm, nbl = (dummyi, dummyi, dummy64, dummy64, dummy32, dummy8), 0, 0, 0
            nfcnt = dummy32
        else:
            nxt, nnf, nm, nbl = arrays(p + 1)
            nfcnt = cp.zeros(max(nnf, 1), dtype=cp.uint32)
        launch_slices(store, "fine4_rank", 1, gargs + cur + (fpos, cp.asarray(np.array([bl], dtype=np.uint64)), cp.zeros(1, dtype=cp.uint64),
                                                             pool, rsum, csum, np.int32(0 if last else 1)) + nxt + (nfcnt,), 0, 2, 8 * STR)
        tick("t_rank")
        cur, nf, m, bl, fcnt = nxt, nnf, nm, nbl, nfcnt
    del pool

    return np.full(1, K, dtype=np.uint64)


def sort_fine4(fpos, nf, pool):
    """fine4's sort of each fine bucket in place (32-bit keys): a warp per bucket of up to 32, a CTA per bucket of up to 4096, a sort per
    bucket above"""
    mod = module()
    mid = cp.empty(nf, dtype=cp.uint32)
    big = cp.empty(nf, dtype=cp.uint32)
    nmid = cp.zeros(1, dtype=cp.uint32)
    nbig = cp.zeros(1, dtype=cp.uint32)
    mod.get_function("fine4_sort_small")((-(-nf * 32 // 256),), (256,), (fpos, np.int64(nf), pool, mid, nmid, big, nbig))
    k_mid, k_big = int(nmid.get()[0]), int(nbig.get()[0])
    STATS["fine_mid"] += k_mid
    STATS["fine_big"] += k_big
    if k_mid:
        mod.get_function("fine4_sort_mid")((k_mid,), (256,), (fpos, mid, pool))
    if k_big:
        fp = fpos.get()
        for w in big[:k_big].get().tolist():
            a, b = int(fp[w]), int(fp[w + 1])
            pool[a:b] = cp.sort(pool[a:b])


def pass_arrays(Gb, plans, shifts, cnts, p):
    """The device arrays of pass p of every grid (an empty run for grids with fewer passes): d0, d1, foff, fbase, fstart, fk, and the
    number of fine buckets, each grid's keys and the keys below its run"""
    d0 = np.zeros(Gb, dtype=np.int64)
    d1 = np.zeros(Gb, dtype=np.int64)
    foff = np.zeros(Gb, dtype=np.uint64)
    fbase = np.zeros(Gb, dtype=np.uint64)
    below = np.zeros(Gb, dtype=np.uint64)
    keys = np.zeros(Gb, dtype=np.int64)
    fs, fk = [], []
    nf = 0
    nofs = 0
    for g in range(Gb):
        if p >= len(plans[g]):
            continue
        a, b, m, bl = plans[g][p]
        st, kk, nfg = fine_split(cnts[g], shifts[g], a, b)
        d0[g], d1[g], foff[g], fbase[g], below[g], keys[g] = a, b, nofs, nf, bl, m
        fs.append(st)
        fk.append(kk)
        nf += nfg
        nofs += b - a
    if nf >= 2 ** 32:
        raise MemoryError("too many fine buckets in one ranking pass")
    fs = np.concatenate(fs).astype(np.uint32) if fs else np.zeros(1, dtype=np.uint32)
    fk = np.concatenate(fk) if fk else np.zeros(1, dtype=np.uint8)
    dev = tuple(cp.asarray(x) for x in (d0, d1, foff, fbase, fs, fk))

    return dev, nf, keys, below, fbase


def rank_fine3(store, batch, rsum, csum):
    """Memory mode's rank sums of a batch of grids (rsum, csum: grid x cell, added) by batched passes, one grid per CTA over slices:
    R's bucket counts (screen5_count), then pass by pass every grid's next run of buckets: fine counts (counted in the pass before),
    places, sorted fine buckets and a rank sweep that also counts the next pass. Returns each grid's valid keys (K)"""
    mod = module()
    Gb = batch.G
    params, cb, cs = batch.targs
    cellw = (cs.astype(cp.uint32) << 16) | cb.astype(cp.uint32)
    gargs = (np.int32(Gb), np.int64(batch.n), batch.c1, batch.c2, batch.sgn, params, cellw)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    tick(None)
    cnt = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
    launch_slices(store, "screen5_count", Gb, gargs + (cnt,), s5_smem(), 1, 8 * STR)
    cnts = cnt.get().astype(np.int64)
    del cnt
    bad = np.flatnonzero(cnts.sum(axis=1) != K)
    if len(bad):
        STATS["recount"] = STATS.get("recount", 0) + len(bad)
        c64 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        dummy = cp.zeros(1, dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(0), dummy, dummy))
        cnts = c64.get().astype(np.int64)
        del c64
    tick("t_count")
    shifts = [batch.shifts(g) for g in range(Gb)]
    cap = pool_capacity(store, FINE_BYTES)
    share = max(1, cap // Gb)
    plans = [plan_passes(cnts[g:g + 1, :int(batch.nb[g]) + 2], batch.nb[g:g + 1], share)[0] for g in range(Gb)]
    P = max((len(x) for x in plans), default=0)
    if P == 0:
        return np.full(Gb, K, dtype=np.uint64)
    pool = cp.empty(min(cap, sum(max((m for _, _, m, _ in pl), default=0) for pl in plans)), dtype=cp.uint64)
    dummy8 = cp.zeros(1, dtype=cp.uint8)
    dummy32 = cp.zeros(1, dtype=cp.uint32)
    dummy64 = cp.zeros(1, dtype=cp.uint64)
    dummyi = cp.zeros(1, dtype=cp.int64)
    cur, nf, keys, below, fbase = pass_arrays(Gb, plans, shifts, cnts, 0)
    fcnt = cp.zeros(max(nf, 1), dtype=cp.uint32)
    launch_slices(store, "fine3_count", Gb, gargs + cur + (np.int32(0), fcnt, dummy64, dummy64), 0, 1, 8 * STR)
    tick("t_count")
    for p in range(P):
        STATS["passes"] += 1
        cp.get_default_memory_pool().free_all_blocks()
        fpos = cp.zeros(nf + 1, dtype=cp.uint64)
        cp.cumsum(fcnt[:nf], out=fpos[1:])
        pb = fpos[cp.asarray(fbase.astype(np.int64))]
        if int(fpos[nf].get()) != int(keys.sum()):
            raise RuntimeError(f"ranking pass {p}: {int(fpos[nf].get())} keys in the fine buckets, {int(keys.sum())} counted")
        del fcnt
        fcur = fpos[:nf].copy()
        tick("t_scan")
        launch_slices(store, "fine3_count", Gb, gargs + cur + (np.int32(1), dummy32, fcur, pool), 0, 1, 8 * STR)
        del fcur
        tick("t_place")
        sort_fine(fpos, nf, pool)
        tick("t_sort")
        last = p + 1 == P
        if last:
            nxt, nnf, nkeys, nbelow, nfbase = (dummyi, dummyi, dummy64, dummy64, dummy32, dummy8), 0, None, None, None
            nfcnt = dummy32
        else:
            nxt, nnf, nkeys, nbelow, nfbase = pass_arrays(Gb, plans, shifts, cnts, p + 1)
            nfcnt = cp.zeros(max(nnf, 1), dtype=cp.uint32)
        launch_slices(store, "fine3_rank", Gb, gargs + cur + (fpos, cp.asarray(below), pb, pool, rsum, csum, np.int32(0 if last else 1))
                      + nxt + (nfcnt,), 0, 1, 8 * STR)
        tick("t_rank")
        cur, nf, keys, below, fbase, fcnt = nxt, nnf, nkeys, nbelow, nfbase, nfcnt
    del pool

    return np.full(Gb, K, dtype=np.uint64)


BRANK_TARGET = 2048
BRANK_BYTES = 34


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


def rank_brank(store, batch, rsum, csum, rcnt=None, ccnt=None):
    """The rank sums of a batch of grids by bucket ranking per pass, one grid at a time with the whole pool: each pass emits a run of
    R's buckets (key and cell pair), cuts it into fine buckets of about BRANK_TARGET keys, writes them in fine-bucket order by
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
    params, cb, cs = batch.targs
    cellw = (cs.astype(cp.uint32) << 16) | cb.astype(cp.uint32)
    sizes = store.layout.sizes.astype(np.int64)
    K = int((sizes * (sizes - 1)).sum())
    tick(None)
    if not store.lam:
        c64 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(1), rcnt, ccnt))
        cnts = c64.get().astype(np.int64)
        del c64
        Ks = cnts.sum(axis=1).astype(np.uint64)
    else:
        cnt = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint32)
        gargs_all = (np.int32(Gb), np.int64(batch.n), batch.c1, batch.c2, batch.sgn, params, cellw)
        launch_slices(store, "screen5_count", Gb, gargs_all + (cnt,), s5_smem(), 1, 8 * STR)
        cnts = cnt.get().astype(np.int64)
        del cnt
        Ks = np.full(Gb, K, dtype=np.uint64)
    if store.lam and np.any(cnts.sum(axis=1) != K):
        STATS["recount"] = STATS.get("recount", 0) + 1
        c64 = cp.zeros((Gb, MM_STRIDE), dtype=cp.uint64)
        dummy = cp.zeros(1, dtype=cp.uint64)
        launch_sweep(store, "sweep_count", batch, (c64, np.int32(0), dummy, dummy))
        cnts = c64.get().astype(np.int64)
        del c64
    tick("t_count")
    cap = pool_capacity(store, BRANK_BYTES)
    plans = [plan_passes(cnts[g:g + 1, :int(batch.nb[g]) + 2], batch.nb[g:g + 1], cap)[0] for g in range(Gb)]
    size = max([m for pl in plans for _, _, m, _ in pl] + [1])
    keysA = cp.empty(size, dtype=cp.uint64)
    posA = cp.empty(size, dtype=cp.uint64)
    keysB = cp.empty(size, dtype=cp.uint64)
    posB = cp.empty(size, dtype=cp.uint64)
    lists = None
    for g in range(Gb):
        if store.lam:
            gargs = (np.int32(1), np.int64(batch.n), batch.c1[g:g + 1], batch.c2[g:g + 1], batch.sgn[g:g + 1], params[g:g + 1],
                     cellw[g:g + 1])
        else:
            gargs = (np.int32(1), np.int64(batch.n), batch.a[g:g + 1], batch.b[g:g + 1], batch.net[g:g + 1], params[g:g + 1],
                     cellw[g:g + 1])
        targs = tuple(x[g:g + 1] for x in batch.targs)
        nb = int(batch.nb[g])
        shifts = batch.shifts(g)
        runs = plans[g]
        for d0, d1, m, below in runs:
            STATS["passes"] += 1
            cursor = cp.zeros(1, dtype=cp.uint64)
            launch_slices(store, "brank_emit", 1, gargs + (np.int64(d0), np.int64(d1), cursor, keysA, posA), 0, 2, 8 * STR)
            if int(cursor.get()[0]) != m:
                raise RuntimeError(f"ranking pass: {int(cursor.get()[0])} keys emitted, {m} counted")
            tick("t_emit")
            c = cnts[g, :nb + 2].astype(np.float64)
            kk = np.ceil(np.log2(np.maximum(c[d0:d1] / BRANK_TARGET, 1.0))).astype(np.int64)
            kk = np.minimum(kk, shifts[d0:d1])
            dd = np.arange(d0, d1)
            kk[(dd == 0) | (dd == nb + 1)] = 0
            fst = np.concatenate([[0], np.cumsum(np.int64(1) << kk)])
            nf = int(fst[-1])
            if nf >= 1 << 24:
                raise MemoryError("too many fine buckets in one ranking pass")
            pass_args = (np.int64(d0), np.int64(d1), cp.asarray(fst[:-1].astype(np.uint32)), cp.asarray(kk.astype(np.uint8)))
            fcnt = cp.zeros(nf, dtype=cp.uint32)
            bad = cp.zeros(1, dtype=cp.uint32)
            mod.get_function("pool_fcount")((-(-m // 256),), (256,), (keysA, np.int64(m)) + targs + pass_args + (fcnt, bad))
            start = cp.zeros(nf + 1, dtype=cp.uint32)
            cp.cumsum(fcnt, out=start[1:])
            del fcnt
            if int(bad.get()[0]):
                raise RuntimeError("ranking pass: a pool key outside its run")
            tick("t_fcount")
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
            tick("t_scatter")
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
                    STATS["fine_big"] += 1
                    b0, b1 = int(st[d]), int(st[d + 1])
                    seg = sk[b0:b1].copy()
                    idx = kernel_gpu.permutation_sort(seg)
                    mod.get_function("pool_sums")((-(-(b1 - b0) // 256),), (256,), (seg, idx, sp[b0:b1], np.int64(b1 - b0),
                                                                                    np.uint64(below + b0), rsum[g], csum[g]))
            tick("t_rank")
    del keysA, posA, keysB, posB

    return Ks


SPT = 256
SPCAP = 2048
_dummy = {}


def dummy_u32():
    if "u32" not in _dummy:
        _dummy["u32"] = cp.zeros(1, dtype=cp.uint32)
    return _dummy["u32"]


def sort_fine(fpos, nf, pool):
    """Sort each fine bucket of the pool in place: a warp per bucket of up to 32 keys, a CTA per bucket of up to FSORT_CTA, a sort per
    bucket above"""
    mod = module()
    mid = cp.empty(nf, dtype=cp.uint32)
    big = cp.empty(nf, dtype=cp.uint32)
    nmid = cp.zeros(1, dtype=cp.uint32)
    nbig = cp.zeros(1, dtype=cp.uint32)
    mod.get_function("fine_sort_small")((-(-nf * 32 // 256),), (256,), (fpos, np.int64(nf), pool, mid, nmid, big, nbig))
    k_mid, k_big = int(nmid.get()[0]), int(nbig.get()[0])
    STATS["fine_mid"] += k_mid
    STATS["fine_big"] += k_big
    if k_mid:
        mod.get_function("fine_sort_mid")((k_mid,), (256,), (fpos, mid, pool))
    if k_big:
        fp = fpos.get()
        for w in big[:k_big].get().tolist():
            a, b = int(fp[w]), int(fp[w + 1])
            pool[a:b] = cp.sort(pool[a:b])


def store_of(layout):
    """The layout's sweep store, made on first use from its influence matrix (layout.inf_mat)"""
    if getattr(layout, "sweep", None) is None:
        layout.sweep = Store(layout.inf_mat, layout, layout.lam)
    return layout.sweep
