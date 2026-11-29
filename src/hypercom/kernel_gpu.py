"""Grid kernels on an NVIDIA GPU (CuPy): exact ranks, memory-mode ranks and screening bounds, the same integer sums as the CPU
kernels, so the same scores and bounds bit for bit

Exact scoring and memory mode (score_grids_gpu), per grid:
1. Keys: each entry's order-preserving uint64 key (0 if skipped) into one array: from Q = (a b) / F of the influence blocks, with
   IEEE round-to-nearest multiply and divide (no fused multiply-add), or in memory mode from Λ's tiles and the per-cell key parts
   (f2.grid_keys, made on the CPU).
2. Sort: the keys sorted in place with the permutation (thrust's stable sort by key); the skipped (0) come first, z of them.
3. Rank and sum: each sorted key's min rank - 1 is the start of its run of equal keys minus z, added to its entry's row and column
   sums with integer atomics (any order gives the same sums; the counts come from step 1).
When the permutation does not fit (PERMUTE_BYTES per entry), the keys are sorted alone and step 3 is a pass over tiles of TR rows x
TC columns (sums and counts added up per row by each warp and per column by each thread, then atomics): each entry's key is made again and its min rank - 1 is its lower bound in the sorted keys minus z, found through fences (every
FENCE-th sorted key, held in the L2 cache; a table over the top CELL_BITS bits of the key range gives the fences to search) and a
window of FENCE keys.
Only the integer sums come back; scores are divided on the CPU (kernel_cpu.rank_mean). Memory on the GPU: the influence blocks (8 B
per entry) or Λ's tiles (3 B), the keys and permutation with the sort's buffers (PERMUTE_BYTES), or the keys and the
sort's buffer (SEARCH_BYTES).

Screening (screen_grids_gpu): R's bucket table from R's key sample (gathered on the GPU, made on the CPU by buckets.make_buckets),
each bucket's entries counted with atomics, then each entry's bound sums as screen_cpu adds them; bounds divided on the CPU.

The influence blocks or tiles are uploaded once per layout. Grids that do not fit on the GPU (MEMORY_FRACTION of the card) are scored
on the CPU, with a message.
"""
import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

from hypercom import buckets
from hypercom import kernel_cpu
from hypercom import screen_cpu

MEMORY_FRACTION = 0.8
TR = 32
TC = 256
FENCE = 64
SEARCH_BYTES = 17
PERMUTE_BYTES = 33
CELL_BITS = 20

SOURCE = r"""
typedef unsigned long long u64;
typedef long long i64;
#define TR 32
#define SIGN 0x8000000000000000ULL

__device__ __forceinline__ u64 flip_key(u64 u){
  return u ^ ((0ULL - (u >> 63)) | SIGN);
}

__device__ __forceinline__ bool skipped_bits(u64 u){
  const u64 u2 = u << 1;
  return u2 == 0ULL || u2 > 0xFFE0000000000000ULL;
}

__device__ __forceinline__ i64 lam_value(const unsigned short *lam, i64 t0, i64 ii, i64 jj){
  const i64 I = ii >> 3, J = jj >> 3;
  i64 o;
  if(I <= J) o = t0 + 384 * (J * (J + 1) / 2 + I) + 6 * (8 * (jj & 7) + (ii & 7));
  else o = t0 + 384 * (I * (I + 1) / 2 + J) + 6 * (8 * (ii & 7) + (jj & 7));
  const unsigned short *p = lam + (o >> 1);
  return (i64) p[0] | ((i64) p[1] << 16) | ((i64) p[2] << 32);
}

// The key of entry (ii, jj) of a block, 0 if skipped: from Q = (a b) / F (mode 0) or from Lambda's tiles (mode 1)
__device__ __forceinline__ u64 entry_key(int mode, const double *F, const unsigned short *lam, i64 off, i64 t0, i64 s, i64 st, i64 ii,
                                         i64 jj, const double *a, const double *b, int net, const i64 *c1, const i64 *c2, i64 sgn){
  if(ii == jj) return 0ULL;
  if(mode == 1) return ((u64) (c1[st + ii] + c2[st + jj] + sgn * lam_value(lam, t0, ii, jj))) ^ SIGN;
  const double f = F[off + jj * s + ii];
  const double v = net ? f : __ddiv_rn(__dmul_rn(a[st + ii], b[st + jj]), f);
  const u64 u = (u64) __double_as_longlong(v);
  return skipped_bits(u) ? 0ULL : flip_key(u);
}

#define KEY_ARGS int mode, const double *F, const unsigned short *lam, const i64 *toff, const double *a, const double *b, int net, \
                 const i64 *c1, const i64 *c2, i64 sgn
#define TILE_ARGS const i64 *tb, const i64 *tr0, const i64 *tc0, const i64 *sizes, const i64 *starts, const i64 *offsets
#define TILE_SETUP const i64 t = blockIdx.x, blk = tb[t], s = sizes[blk], st = starts[blk], off = offsets[blk], \
                   t0 = mode == 1 ? toff[blk] : 0, c = tc0[t] + threadIdx.x, r0 = tr0[t], r1 = min(r0 + TR, s); \
                   const bool in = c < s
#define KEY(r) entry_key(mode, F, lam, off, t0, s, st, r, c, a, b, net, c1, c2, sgn)

extern "C" __global__ void write_keys(KEY_ARGS, TILE_ARGS, u64 *keys){
  TILE_SETUP;
  if(!in) return;
  for(i64 r = r0; r < r1; ++r) keys[off + r * s + c] = KEY(r);
}

__device__ __forceinline__ u64 warp_sum(u64 v);

// write_keys, and each row's and column's valid entries counted (per warp and per thread over the tile, then atomics)
extern "C" __global__ void write_keys_counts(KEY_ARGS, TILE_ARGS, u64 *keys, u64 *row_cnt, u64 *col_cnt){
  TILE_SETUP;
  u64 cc = 0;
  for(i64 r = r0; r < r1; ++r){
    u64 one = 0;
    if(in){
      const u64 k = KEY(r);
      keys[off + r * s + c] = k;
      one = k != 0ULL;
    }
    cc += one;
    const u64 wc = warp_sum(one);
    if((threadIdx.x & 31) == 0 && wc) atomicAdd(row_cnt + st + r, wc);
  }
  if(in && cc) atomicAdd(col_cnt + st + c, cc);
}

extern "C" __global__ void take_fences(const u64 *sorted, i64 total, i64 nf, i64 W, u64 *fences){
  const i64 f = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(f < nf) fences[f] = sorted[f * W];
}

// The first fence not below the start of each cell of 2^sh keys from kmin (and nf past the last cell)
extern "C" __global__ void index_cells(const u64 *fences, i64 nf, u64 kmin, i64 sh, i64 ncell, i64 *cell){
  const i64 c = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(c > ncell) return;
  if(c == ncell){
    cell[c] = nf;
    return;
  }
  const u64 k = kmin + ((u64) c << sh);
  i64 lo = 0, hi = nf;
  while(lo < hi){
    const i64 m = (lo + hi) >> 1;
    if(fences[m] < k) lo = m + 1;
    else hi = m;
  }
  cell[c] = lo;
}

// The lower bound of key k (a valid key, in [kmin, kmax]) in the sorted keys: its cell gives the fences to search, the first fence
// not below k gives a window of W keys
__device__ __forceinline__ i64 lower_bound(const u64 *sorted, i64 total, const u64 *fences, i64 nf, i64 W, u64 k, u64 kmin, i64 sh,
                                           const i64 *cell){
  const i64 cl = (i64) ((k - kmin) >> sh);
  i64 lo = cell[cl], hi = cell[cl + 1];
  while(lo < hi){
    const i64 m = (lo + hi) >> 1;
    if(fences[m] < k) lo = m + 1;
    else hi = m;
  }
  if(lo == 0) return 0;
  i64 x = (lo - 1) * W + 1, y = min(lo * W, total);
  while(x < y){
    const i64 m = (x + y) >> 1;
    if(sorted[m] < k) x = m + 1;
    else y = m;
  }
  return x;
}

__device__ __forceinline__ u64 warp_sum(u64 v){
  for(int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

extern "C" __global__ void rank_sums(KEY_ARGS, TILE_ARGS, const u64 *sorted, i64 total, const u64 *fences, i64 nf, i64 W, i64 z,
                                     u64 kmin, i64 sh, const i64 *cell, u64 *row_sum, u64 *row_cnt, u64 *col_sum, u64 *col_cnt){
  TILE_SETUP;
  u64 cs = 0, cc = 0;
  for(i64 r = r0; r < r1; ++r){
    u64 v = 0, one = 0;
    if(in){
      const u64 k = KEY(r);
      if(k){
        v = (u64) (lower_bound(sorted, total, fences, nf, W, k, kmin, sh, cell) - z);
        one = 1;
      }
    }
    cs += v;
    cc += one;
    const u64 ws = warp_sum(v), wc = warp_sum(one);
    if((threadIdx.x & 31) == 0 && wc){
      atomicAdd(row_sum + st + r, ws);
      atomicAdd(row_cnt + st + r, wc);
    }
  }
  if(in && cc){
    atomicAdd(col_sum + st + c, cs);
    atomicAdd(col_cnt + st + c, cc);
  }
}

// Each sorted key's min rank - 1 (the first position of its run, minus the z skipped keys before it) added to its entry's row and
// column sums (integer atomics on arrays that stay in the L2 cache). A key equal to the one before it searches back for the start of
// its run; an entry's block, row and column come from its position (blocks found by binary search, rows by 32-bit division)
extern "C" __global__ void sorted_sums(const u64 *sorted, const u64 *idx, i64 total, i64 z, const i64 *sizes, const i64 *starts,
                                       const i64 *offsets, i64 nblocks, u64 *row_sum, u64 *col_sum){
  const i64 v = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(v < z || v >= total) return;
  const u64 k = sorted[v];
  i64 lo = v;
  if(v > z && sorted[v - 1] == k){
    lo = z;
    i64 hi = v;
    while(lo < hi){
      const i64 m = (lo + hi) >> 1;
      if(sorted[m] < k) lo = m + 1;
      else hi = m;
    }
  }
  const u64 rank = (u64) (lo - z), p = idx[v];
  i64 b0 = 0, b1 = nblocks;
  while(b1 - b0 > 1){
    const i64 m = (b0 + b1) >> 1;
    if((u64) offsets[m] <= p) b0 = m;
    else b1 = m;
  }
  const u64 q = p - (u64) offsets[b0];
  const i64 s = sizes[b0], st = starts[b0];
  i64 ii, jj;
  if(q < 0xFFFFFFFFULL){
    const unsigned int q32 = (unsigned int) q, s32 = (unsigned int) s, i32 = q32 / s32;
    ii = i32;
    jj = q32 - i32 * s32;
  } else {
    ii = (i64) (q / (u64) s);
    jj = (i64) q - ii * s;
  }
  atomicAdd(row_sum + st + ii, rank);
  atomicAdd(col_sum + st + jj, rank);
}

__device__ __forceinline__ i64 locate(u64 key, u64 lo, i64 cshift, u64 mask, i64 ncoarse, const u64 *cell_base, const u64 *cell_shift,
                                      i64 nb){
  if(key < lo) return 0;
  const u64 x = key - lo, cl = x >> cshift;
  if(cl >= (u64) ncoarse) return nb + 1;
  return (i64) (cell_base[cl] + ((x & mask) >> cell_shift[cl]));
}

#define BUCKET_ARGS u64 lo, i64 cshift, u64 mask, i64 ncoarse, const u64 *cell_base, const u64 *cell_shift, i64 nb
#define LOCATE(k) locate(k, lo, cshift, mask, ncoarse, cell_base, cell_shift, nb)

// R's key sample: every step-th entry of each block counted column-major from its first
extern "C" __global__ void sample_keys(KEY_ARGS, const i64 *sizes, const i64 *starts, const i64 *offsets, const i64 *sfirst, i64 nblocks,
                                       i64 step, i64 ns, u64 *skeys){
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= ns) return;
  i64 lo = 0, hi = nblocks;
  while(hi - lo > 1){
    const i64 m = (lo + hi) >> 1;
    if(sfirst[m] <= k) lo = m;
    else hi = m;
  }
  const i64 blk = lo, s = sizes[blk], st = starts[blk], off = offsets[blk], t0 = mode == 1 ? toff[blk] : 0;
  const i64 q = (k - sfirst[blk]) * step, jj = q / s, ii = q - jj * s;
  skeys[k] = entry_key(mode, F, lam, off, t0, s, st, ii, jj, a, b, net, c1, c2, sgn);
}

extern "C" __global__ void count_buckets(KEY_ARGS, TILE_ARGS, BUCKET_ARGS, u64 *cnt){
  TILE_SETUP;
  if(!in) return;
  for(i64 r = r0; r < r1; ++r){
    const u64 k = KEY(r);
    if(k) atomicAdd(cnt + LOCATE(k), 1ULL);
  }
}

extern "C" __global__ void bound_sums(KEY_ARGS, TILE_ARGS, BUCKET_ARGS, const u64 *start, u64 *row_lo, u64 *row_hi, u64 *row_cnt,
                                      u64 *col3){
  TILE_SETUP;
  u64 cl = 0, ch = 0, cskip = 0;
  for(i64 r = r0; r < r1; ++r){
    u64 l = 0, h = 0, one = 0;
    if(in){
      const u64 k = KEY(r);
      if(k){
        const i64 d = LOCATE(k);
        l = start[d];
        h = start[d + 1];
        one = 1;
      } else {
        ++cskip;
      }
    }
    cl += l;
    ch += h;
    const u64 wl = warp_sum(l), wh = warp_sum(h), wc = warp_sum(one);
    if((threadIdx.x & 31) == 0 && wc){
      atomicAdd(row_lo + st + r, wl);
      atomicAdd(row_hi + st + r, wh);
      atomicAdd(row_cnt + st + r, wc);
    }
  }
  if(in){
    atomicAdd(col3 + 3 * (st + c), cl);
    atomicAdd(col3 + 3 * (st + c) + 1, ch);
    atomicAdd(col3 + 3 * (st + c) + 2, cskip);
  }
}
"""

_module = None


def module():
    global _module
    if _module is None:
        _module = cp.RawModule(code=SOURCE, options=("--std=c++14",))
    return _module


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


class GpuLayout:
    """A layout's arrays on the GPU: the influence blocks or Λ's tiles (as uint16 words), block sizes, starts and offsets, and the
    tiles of TR x TC entries the kernels take"""

    def __init__(self, layout):
        self.mode = 0 if layout.lam is None else 1
        self.F = cp.asarray(layout.blocks) if self.mode == 0 else cp.zeros(1)
        if self.mode == 1:
            raw = layout.lam.bytes
            raw = raw if len(raw) % 2 == 0 else np.concatenate([raw, np.zeros(1, dtype=np.uint8)])
            self.lam = cp.asarray(raw.view(np.uint16))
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


def resident_bytes(layout):
    return layout.total * 8 if layout.lam is None else len(layout.lam.bytes)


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
        mod.get_function("write_keys_counts")((g.ntiles,), (TC,), ka + g.tiles() + (keys, out[1], out[3]))
        idx = permutation_sort(keys)
        if idx is not None:
            z = int(cp.searchsorted(keys, cp.asarray([1], dtype=cp.uint64), side="left")[0])
            mod.get_function("sorted_sums")((-(-total // 256),), (256,), (keys, idx, np.int64(total), np.int64(z), g.sizes, g.starts,
                                                                         g.offsets, np.int64(len(layout.sizes)), out[0], out[2]))
            sums = out.get().astype(np.int64)
            del keys, idx, out
            return sums[0], sums[1], sums[2], sums[3], total - z
    mod.get_function("write_keys")((g.ntiles,), (TC,), ka + g.tiles() + (keys,))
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
        mod.get_function("rank_sums")((g.ntiles,), (TC,), ka + g.tiles() + (keys, np.int64(total), fences, np.int64(nf), np.int64(FENCE),
                                                                           np.int64(z), np.uint64(kmin), np.int64(sh), cell, out[0],
                                                                           out[1], out[2], out[3]))
        del cell
    sums = out.get().astype(np.int64)
    del keys, fences, out

    return sums[0], sums[1], sums[2], sums[3], total - z


def rank_sums_gpu(layout, A, B, lig, rec, permute=True):
    """Integer rank sums of every exact grid on the GPU, as kernel_cpu.rank_grids returns them"""
    g = gpu_layout(layout)
    G = len(lig)
    sums = [np.zeros((G, layout.n), dtype=np.int64) for _ in range(4)]
    K = np.zeros(G, dtype=np.int64)
    At = cp.asarray(np.ascontiguousarray(A.T))
    Bc = cp.asarray(np.ascontiguousarray(B))
    ones = cp.ones(layout.n)
    for k in range(G):
        net = bool(lig[k] < 0)
        ka = key_args(g, ones if net else At[lig[k]], ones if net else Bc[rec[k]], net, None, None, 1)
        rs, rc, cs, cc, K[k] = rank_grid_gpu(layout, g, ka, permute)
        sums[0][k], sums[1][k], sums[2][k], sums[3][k] = rs, rc, cs, cc

    return sums, K


def fits(layout, per_entry):
    need = resident_bytes(layout) + layout.total * per_entry + (64 << 20)
    if layout.gpu is not None:
        need -= resident_bytes(layout)
    return need <= gpu_budget(), need


def score_grids_gpu(layout, A, B, lig, rec, threads, key_parts=None):
    """Score many grids on the GPU

    `score_grids_gpu` returns the sender and receiver scores of a list of grids

    This function takes the same arguments as kernel_cpu.score_grids_cpu and gives the same scores; in memory mode (a layout with
    tiles) key_parts(net, a, b) gives each grid's per-cell key parts (f2.grid_keys). When the grids do not fit the GPU's memory it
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
    ok, need = fits(layout, SEARCH_BYTES)
    permute = fits(layout, PERMUTE_BYTES)[0]
    if not ok:
        print(f"  grids of {layout.total} entries need ~{need / 2**30:.1f} GiB on the GPU, more than available: scoring on the CPU")
        if layout.lam is not None:
            from hypercom import f2
            return f2.score_grids_lambda(layout, A, B, lig, rec, threads)
        return kernel_cpu.score_grids_cpu(layout, A, B, lig, rec, threads)
    g = gpu_layout(layout)
    G = len(lig)
    n = layout.n
    sender = np.empty((n, G))
    receiver = np.empty((n, G))
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)
    At_gpu = cp.asarray(At)
    Bc_gpu = cp.asarray(Bc)
    ones = cp.ones(n)
    for k in range(G):
        net = bool(lig[k] < 0)
        if layout.lam is None:
            ka = key_args(g, ones if net else At_gpu[lig[k]], ones if net else Bc_gpu[rec[k]], net, None, None, 1)
        else:
            c1, c2 = key_parts(net, np.ones(n) if net else At[lig[k]], np.ones(n) if net else Bc[rec[k]])
            ka = key_args(g, None, None, False, cp.asarray(c1), cp.asarray(c2), -1 if net else 1)
        rs, rc, cs, cc, K = rank_grid_gpu(layout, g, ka, permute)
        denom = np.float64(K - 1)
        sender[:, k] = kernel_cpu.rank_mean(rs, rc, denom)
        receiver[:, k] = kernel_cpu.rank_mean(cs, cc, denom)

    return sender, receiver


def screen_grids_gpu(layout, A, B, lig, rec, threads, key_parts=None):
    """Bound the sender and receiver scores of many grids on the GPU, as screen_cpu.screen_blocks (or f2.screen_lambda in memory mode,
    with key_parts) bounds them; four cell x grid arrays in layout order"""
    names = ["sender_lo", "sender_hi", "receiver_lo", "receiver_hi"]
    ok, need = fits(layout, 1)
    if not ok:
        print(f"  grids of {layout.total} entries need ~{need / 2**30:.1f} GiB on the GPU, more than available: screening on the CPU")
        if layout.lam is not None:
            from hypercom import f2
            return f2.screen_lambda(layout, A, B, lig, rec, threads)
        return screen_cpu.screen_blocks(layout, A, B, lig, rec, threads)
    if layout.lam is not None:
        from hypercom import f2
        f2.check_tiles(A, B, layout.lam.entries)
    mod = module()
    g = gpu_layout(layout)
    G = len(lig)
    n = layout.n
    out = [np.empty((G, n)) for _ in range(4)]
    step = buckets.sample_step(layout.total)
    sfirst = buckets.sample_count(layout.sizes, step)
    ns = int(sfirst[-1])
    sfirst_gpu = cp.asarray(sfirst)
    skeys = cp.empty(ns + 1, dtype=cp.uint64)
    cell_base = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    cell_shift = np.empty(1 << buckets.COARSE_BITS, dtype=np.uint64)
    At = np.ascontiguousarray(A.T)
    Bc = np.ascontiguousarray(B)
    At_gpu = cp.asarray(At)
    Bc_gpu = cp.asarray(Bc)
    for k in range(G):
        if layout.lam is None:
            ka = key_args(g, At_gpu[lig[k]], Bc_gpu[rec[k]], False, None, None, 1)
        else:
            c1, c2 = key_parts(False, At[lig[k]], Bc[rec[k]])
            ka = key_args(g, None, None, False, cp.asarray(c1), cp.asarray(c2), 1)
        mod.get_function("sample_keys")((-(-ns // 256),), (256,), ka + (g.sizes, g.starts, g.offsets, sfirst_gpu,
                                                                        np.int64(len(layout.sizes)), np.int64(step), np.int64(ns), skeys))
        lo, cshift, mask, ncoarse, nb = buckets.make_buckets(skeys[:ns].get(), ns, cell_base, cell_shift)
        bk = (np.uint64(lo), np.int64(cshift), np.uint64(mask), np.int64(ncoarse), cp.asarray(cell_base), cp.asarray(cell_shift),
              np.int64(nb))
        cnt = cp.zeros(nb + 2, dtype=cp.uint64)
        mod.get_function("count_buckets")((g.ntiles,), (TC,), ka + g.tiles() + bk + (cnt,))
        start = cp.zeros(nb + 3, dtype=cp.uint64)
        start[1:] = cp.cumsum(cnt)
        rows = cp.zeros((3, n), dtype=cp.uint64)
        col3 = cp.zeros(3 * n, dtype=cp.uint64)
        mod.get_function("bound_sums")((g.ntiles,), (TC,), ka + g.tiles() + bk + (start, rows[0], rows[1], rows[2], col3))
        r = rows.get().astype(np.int64)
        denom = np.float64(int(start[nb + 2].get())) - 1.0
        screen_cpu.write_bounds(r[0], r[1], r[2], col3.get().astype(np.int64), layout.sizes, layout.row_sample, denom, out[0][k], out[1][k],
                                out[2][k], out[3][k], 0, n)

    return {nm: np.ascontiguousarray(v.T) for nm, v in zip(names, out)}
