// gpu/grid.cuh: the GPU's grid kernels (CUDA, compiled at run time by NVRTC in the Python port; R never compiles it): order-preserving
// keys of the grid entries (keys.h, shared with the CPU kernels), screening bounds and exact / memory-mode rank sums by bucket ranking,
// with the global-sort path for grids of 2^32 entries or more. The same integer sums as the CPU kernels: hypercom-py's tests compare
// them bit for bit. Launch geometry and the Python side: hypercom-py's kernel_gpu.py.
#include "hypercom/keys.h"
typedef unsigned long long u64;
typedef long long i64;
#define TR 256
#define TC 32

// Entry (ii, jj) of Lambda's block whose tiles start at byte t0 (as uint16 words; tiles at or above the diagonal, the mirror below)
__device__ __forceinline__ i64 lam_value(const unsigned short *lam, i64 t0, i64 ii, i64 jj){
  const i64 o = t0 + (i64) ((ii >> 3) <= (jj >> 3) ? hc::tile_offset48(ii, jj) : hc::tile_offset48(jj, ii));
  const unsigned short *p = lam + (o >> 1);
  return (i64) p[0] | ((i64) p[1] << 16) | ((i64) p[2] << 32);
}

#ifndef INTDIV
#define INTDIV 1
#endif
// RN(RN(a b) / f) as bits: the integer division when both are normal, else the FP64 one
__device__ __forceinline__ u64 quot_bits(double a, double b, double f){
  const double x = __dmul_rn(a, b);
#if INTDIV
  const u64 bx = (u64) __double_as_longlong(x), bf = (u64) __double_as_longlong(f);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(bf) && hc::div_bits(bx, bf, &q)) return q;
#endif
  return (u64) __double_as_longlong(__ddiv_rn(x, f));
}

// The key of entry (ii, jj) of a block, 0 if skipped: from Q = (a b) / F (mode 0) or from Lambda's tiles (mode 1)
__device__ __forceinline__ u64 entry_key(int mode, const double *F, const unsigned short *lam, i64 off, i64 t0, i64 s, i64 st, i64 ii,
                                         i64 jj, const double *a, const double *b, int net, const i64 *c1, const i64 *c2, i64 sgn){
  if(ii == jj) return 0ULL;
  if(mode == 1) return ((u64) (c1[st + ii] + c2[st + jj] + sgn * lam_value(lam, t0, ii, jj))) ^ 0x8000000000000000ULL;
  const double f = F[off + jj * s + ii];
  const u64 u = net ? (u64) __double_as_longlong(f) : quot_bits(a[st + ii], b[st + jj], f);
  return zero_or_nan(u) ? 0ULL : flip_key(u);
}

#define KEY_ARGS int mode, const double *F, const unsigned short *lam, const i64 *toff, const double *a, const double *b, int net, \
                 const i64 *c1, const i64 *c2, i64 sgn
#define TILE_ARGS const i64 *tb, const i64 *tr0, const i64 *tc0, const i64 *sizes, const i64 *starts, const i64 *offsets
// A tile = TR rows (one per thread, so a warp reads 32 consecutive entries of a column-major block) x TC columns
#define TILE_SETUP const i64 t = blockIdx.x, blk = tb[t], s = sizes[blk], st = starts[blk], off = offsets[blk], \
                   t0 = mode == 1 ? toff[blk] : 0, r = tr0[t] + threadIdx.x, cb = tc0[t], ce = min(cb + TC, s); \
                   const bool in = r < s
#define KEY(c) entry_key(mode, F, lam, off, t0, s, st, r, c, a, b, net, c1, c2, sgn)
#define LANE0 ((threadIdx.x & 31) == 0)

extern "C" __global__ void write_keys(KEY_ARGS, TILE_ARGS, u64 *keys){
  TILE_SETUP;
  if(!in) return;
  for(i64 c = cb; c < ce; ++c) keys[off + c * s + r] = KEY(c);
}

__device__ __forceinline__ u64 warp_sum(u64 v);

// write_keys, and each row's and column's valid entries counted (rows per thread; columns per warp, then per tile in shared memory)
extern "C" __global__ void write_keys_counts(KEY_ARGS, TILE_ARGS, u64 *keys, u64 *row_cnt, u64 *col_cnt){
  TILE_SETUP;
  __shared__ u64 scc[TC];
  if(threadIdx.x < TC) scc[threadIdx.x] = 0;
  __syncthreads();
  u64 rc = 0;
  for(i64 c = cb; c < ce; ++c){
    u64 one = 0;
    if(in){
      const u64 k = KEY(c);
      keys[off + c * s + r] = k;
      one = k != 0ULL;
    }
    rc += one;
    const u64 wc = warp_sum(one);
    if(LANE0 && wc) atomicAdd(scc + (c - cb), wc);
  }
  __syncthreads();
  if(threadIdx.x < ce - cb && scc[threadIdx.x]) atomicAdd(col_cnt + st + cb + threadIdx.x, scc[threadIdx.x]);
  if(in && rc) atomicAdd(row_cnt + st + r, rc);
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
  __shared__ u64 scs[TC], scc[TC];
  if(threadIdx.x < TC){
    scs[threadIdx.x] = 0;
    scc[threadIdx.x] = 0;
  }
  __syncthreads();
  u64 rs = 0, rc = 0;
  for(i64 c = cb; c < ce; ++c){
    u64 v = 0, one = 0;
    if(in){
      const u64 k = KEY(c);
      if(k){
        v = (u64) (lower_bound(sorted, total, fences, nf, W, k, kmin, sh, cell) - z);
        one = 1;
      }
    }
    rs += v;
    rc += one;
    const u64 ws = warp_sum(v), wc = warp_sum(one);
    if(LANE0 && wc){
      atomicAdd(scs + (c - cb), ws);
      atomicAdd(scc + (c - cb), wc);
    }
  }
  __syncthreads();
  if(threadIdx.x < ce - cb && scc[threadIdx.x]){
    atomicAdd(col_sum + st + cb + threadIdx.x, scs[threadIdx.x]);
    atomicAdd(col_cnt + st + cb + threadIdx.x, scc[threadIdx.x]);
  }
  if(in && rc){
    atomicAdd(row_sum + st + r, rs);
    atomicAdd(row_cnt + st + r, rc);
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
    const unsigned int q32 = (unsigned int) q, s32 = (unsigned int) s, j32 = q32 / s32;
    jj = j32;
    ii = q32 - j32 * s32;
  } else {
    jj = (i64) (q / (u64) s);
    ii = (i64) q - jj * s;
  }
  atomicAdd(row_sum + st + ii, rank);
  atomicAdd(col_sum + st + jj, rank);
}

// The bucket of key (keys.h's bucket_of, as the CPU's screening finds it) in the table of cell_base / cell_shift
__device__ __forceinline__ i64 locate(u64 key, u64 lo, i64 cshift, u64 mask, i64 ncoarse, const u64 *cell_base, const u64 *cell_shift,
                                      i64 nb){
  return (i64) hc::bucket_of(key, lo, (int) cshift, mask, (u64) ncoarse, (u64) nb, [&](u64 c, u64 &base, u64 &shift){
    base = cell_base[c];
    shift = cell_shift[c];
  });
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
  for(i64 c = cb; c < ce; ++c){
    const u64 k = KEY(c);
    if(k) atomicAdd(cnt + LOCATE(k), 1ULL);
  }
}




// count_buckets32 that also keeps each entry's bucket id (uint16, SKIP_ID for a skipped entry) at the entry's position, so the bounds
// pass (bound_ids) reads 2 bytes instead of making the key again
#define SKIP_ID 0xFFFFu
extern "C" __global__ void count_ids32(KEY_ARGS, TILE_ARGS, BUCKET_ARGS, unsigned int *cnt, unsigned short *ids){
  TILE_SETUP;
  if(!in) return;
  for(i64 c = cb; c < ce; ++c){
    const u64 k = KEY(c);
    unsigned short id = SKIP_ID;
    if(k){
      const i64 d = LOCATE(k);
      atomicAdd(cnt + d, 1u);
      id = (unsigned short) d;
    }
    ids[off + c * s + r] = id;
  }
}

// Bound sums from the ids: each valid entry's bucket bounds start[d] and start[d + 1] (a 32-bit table: fewer than 2^32 entries; half
// the bytes of 64-bit starts, so more of it stays in L1, which the host prefers over shared memory for this kernel) added per row
// (per thread) and per column (one __reduce_add_sync per 16-bit half and warp, then per tile in shared memory)
extern "C" __global__ void bound_ids(const unsigned short *ids, TILE_ARGS, const unsigned *start, u64 *row_lo, u64 *row_hi, u64 *row_cnt,
                                     u64 *col3){
  const i64 t = blockIdx.x, blk = tb[t], s = sizes[blk], st = starts[blk], off = offsets[blk], r = tr0[t] + threadIdx.x, cb = tc0[t],
            ce = min(cb + TC, s);
  const bool in = r < s;
  __shared__ u64 sc[3 * TC];
  if(threadIdx.x < 3 * TC) sc[threadIdx.x] = 0;
  __syncthreads();
  u64 rl = 0, rh = 0, rc = 0;
  const unsigned FULL = 0xFFFFFFFFu;
  for(i64 c = cb; c < ce; ++c){
    unsigned l = 0, h = 0, skip = 0;
    if(in){
      const unsigned id = ids[off + c * s + r];
      if(id != SKIP_ID){
        l = start[id];
        h = start[id + 1];
        ++rc;
      } else {
        skip = 1;
      }
    }
    rl += l;
    rh += h;
    const unsigned l1 = __reduce_add_sync(FULL, l >> 16), l0 = __reduce_add_sync(FULL, l & 0xFFFFu);
    const unsigned h1 = __reduce_add_sync(FULL, h >> 16), h0 = __reduce_add_sync(FULL, h & 0xFFFFu);
    const unsigned ws = __reduce_add_sync(FULL, skip);
    if(LANE0){
      const int q = 3 * (int) (c - cb);
      const u64 wl = ((u64) l1 << 16) + l0, wh = ((u64) h1 << 16) + h0;
      if(wl) atomicAdd(sc + q, wl);
      if(wh) atomicAdd(sc + q + 1, wh);
      if(ws) atomicAdd(sc + q + 2, (u64) ws);
    }
  }
  __syncthreads();
  if(threadIdx.x < 3 * (ce - cb) && sc[threadIdx.x]) atomicAdd(col3 + 3 * (st + cb) + threadIdx.x, sc[threadIdx.x]);
  if(in && rc){
    atomicAdd(row_lo + st + r, rl);
    atomicAdd(row_hi + st + r, rh);
    atomicAdd(row_cnt + st + r, rc);
  }
}

// Bucket ranking (exact scores without a global sort), pass 1: each bucket's valid entries counted (32-bit) and each row's and
// column's valid entries (rows per thread, columns per warp with one reduce instruction, then per tile in shared memory)
extern "C" __global__ void count_cells32(KEY_ARGS, TILE_ARGS, BUCKET_ARGS, unsigned *cnt, u64 *row_cnt, u64 *col_cnt){
  TILE_SETUP;
  __shared__ unsigned scc[TC];
  if(threadIdx.x < TC) scc[threadIdx.x] = 0;
  __syncthreads();
  unsigned rc = 0;
  for(i64 c = cb; c < ce; ++c){
    unsigned one = 0;
    if(in){
      const u64 k = KEY(c);
      if(k){
        atomicAdd(cnt + LOCATE(k), 1u);
        one = 1;
      }
    }
    rc += one;
    const unsigned wc = __reduce_add_sync(0xFFFFFFFFu, one);
    if(LANE0 && wc) atomicAdd(scc + (c - cb), wc);
  }
  __syncthreads();
  if(threadIdx.x < ce - cb && scc[threadIdx.x]) atomicAdd(col_cnt + st + cb + threadIdx.x, (u64) scc[threadIdx.x]);
  if(in && rc) atomicAdd(row_cnt + st + r, (u64) rc);
}

// Partitioned scatter (Zagha and Blelloch's vector radix sort, 1991: a local partition first, so the global writes are runs).
// A tile's entries are partitioned in shared memory by a digit of their bucket (pass A: d >> 8, the super-bucket of 256 buckets;
// pass B: d & 255, within one super-bucket), each digit's run gets its place from one atomic per tile on the digit's cursor, and the
// runs are written out in order: consecutive threads, consecutive addresses.
#define PT 256
#define PCOLS 8
#define PCAP (PT * PCOLS)

// Exclusive scan of 256 counters by a block of 256 threads (counter t in thread t); returns the total in *tot
__device__ __forceinline__ unsigned scan256(unsigned v, unsigned *wsum, unsigned *tot){
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned x = v;
  for(int o = 1; o < 32; o <<= 1){
    const unsigned y = __shfl_up_sync(0xFFFFFFFFu, x, o);
    if(lane >= (unsigned) o) x += y;
  }
  if(lane == 31) wsum[warp] = x;
  __syncthreads();
  if(threadIdx.x < 8){
    unsigned w = wsum[threadIdx.x];
    for(int o = 1; o < 8; o <<= 1){
      const unsigned y = __shfl_up_sync(0xFFu, w, o);
      if(threadIdx.x >= (unsigned) o) w += y;
    }
    wsum[threadIdx.x] = w;
    if(threadIdx.x == 7) *tot = w;
  }
  __syncthreads();
  return x - v + (warp ? wsum[warp - 1] : 0u);
}

struct PartSmem {
  unsigned hist[256], lbase[256], gbase[256], wsum[8], tot;
  u64 key[PCAP];
  unsigned pos[PCAP];
  unsigned char dig[PCAP];
};

// Write the tile's nv entries held per thread (keys k, positions p, digits g, -1 = none) partitioned by digit into okeys / opos at
// cursor[digit base + digit]
template <int N>
__device__ __forceinline__ void partition_write(PartSmem &sm, const u64 *k, const unsigned *p, const int *g, unsigned *cursor, u64 *okeys,
                                                unsigned *opos){
  unsigned lr[N];
  sm.hist[threadIdx.x] = 0;
  __syncthreads();
#pragma unroll
  for(int i = 0; i < N; ++i) lr[i] = g[i] >= 0 ? atomicAdd(sm.hist + g[i], 1u) : 0u;
  __syncthreads();
  const unsigned h = sm.hist[threadIdx.x];
  sm.lbase[threadIdx.x] = scan256(h, sm.wsum, &sm.tot);
  sm.gbase[threadIdx.x] = h ? atomicAdd(cursor + threadIdx.x, h) : 0u;
  __syncthreads();
#pragma unroll
  for(int i = 0; i < N; ++i){
    if(g[i] < 0) continue;
    const unsigned q = sm.lbase[g[i]] + lr[i];
    sm.key[q] = k[i];
    sm.pos[q] = p[i];
    sm.dig[q] = (unsigned char) g[i];
  }
  __syncthreads();
  const unsigned tot = sm.tot;
  for(unsigned q = threadIdx.x; q < tot; q += PT){
    const unsigned dg = sm.dig[q], o = sm.gbase[dg] + (q - sm.lbase[dg]);
    okeys[o] = sm.key[q];
    opos[o] = sm.pos[q];
  }
}

// Pass A: keys from the blocks (tiles of PT rows x PCOLS columns), partitioned by super-bucket into scursor's runs
extern "C" __global__ void __launch_bounds__(PT) scatter_super(KEY_ARGS, const i64 *tb, const i64 *tr0, const i64 *tc0, const i64 *sizes,
                                                              const i64 *starts, const i64 *offsets, BUCKET_ARGS, unsigned *scursor,
                                                              u64 *okeys, unsigned *opos){
  extern __shared__ __align__(16) char smraw[];
  PartSmem &sm = *reinterpret_cast<PartSmem *>(smraw);
  const i64 t = blockIdx.x, blk = tb[t], s = sizes[blk], st = starts[blk], off = offsets[blk], t0 = mode == 1 ? toff[blk] : 0,
            r = tr0[t] + threadIdx.x, cb = tc0[t], ce = min(cb + PCOLS, s);
  const bool in = r < s;
  u64 k[PCOLS];
  unsigned p[PCOLS];
  int g[PCOLS];
#pragma unroll
  for(int i = 0; i < PCOLS; ++i){
    const i64 c = cb + i;
    g[i] = -1;
    k[i] = 0;
    p[i] = 0;
    if(in && c < ce){
      k[i] = entry_key(mode, F, lam, off, t0, s, st, r, c, a, b, net, c1, c2, sgn);
      if(k[i]){
        g[i] = (int) (LOCATE(k[i]) >> 8);
        p[i] = (unsigned) (off + c * s + r);
      }
    }
  }
  partition_write<PCOLS>(sm, k, p, g, scursor, okeys, opos);
}

// Pass B: chunks of up to PCAP entries of one super-bucket (chunk table: super-bucket, first entry, entries), partitioned by bucket
// into fcursor's runs (fcursor + 256 x super-bucket)
extern "C" __global__ void __launch_bounds__(PT) scatter_fine(const unsigned *chunks, const unsigned *nchunks, const u64 *ikeys,
                                                             const unsigned *ipos, BUCKET_ARGS, unsigned *fcursor, u64 *okeys,
                                                             unsigned *opos){
  extern __shared__ __align__(16) char smraw[];
  PartSmem &sm = *reinterpret_cast<PartSmem *>(smraw);
  if(blockIdx.x >= *nchunks) return;
  const unsigned sup = chunks[3 * blockIdx.x], e0 = chunks[3 * blockIdx.x + 1], m = chunks[3 * blockIdx.x + 2];
  u64 k[PCOLS];
  unsigned p[PCOLS];
  int g[PCOLS];
#pragma unroll
  for(int i = 0; i < PCOLS; ++i){
    const unsigned q = i * PT + threadIdx.x;
    g[i] = -1;
    k[i] = 0;
    p[i] = 0;
    if(q < m){
      k[i] = ikeys[e0 + q];
      p[i] = ipos[e0 + q];
      g[i] = (int) (LOCATE(k[i]) & 255);
    }
  }
  partition_write<PCOLS>(sm, k, p, g, fcursor + 256 * sup, okeys, opos);
}

// The chunk table of pass B: super-bucket s's entries [start[256 s], start[256 (s + 1)]) cut in chunks of PCAP (chunk ids from
// cfirst, an exclusive scan of the chunks per super-bucket)
extern "C" __global__ void make_chunks(const unsigned *start, i64 m, i64 nsup, const unsigned *cfirst, unsigned *chunks){
  const i64 sp = blockIdx.x;
  if(sp >= nsup) return;
  const unsigned a0 = start[min((i64) 256 * sp, m)], a1 = start[min((i64) 256 * (sp + 1), m)];
  const unsigned n = (a1 - a0 + PCAP - 1) / PCAP;
  for(unsigned c = threadIdx.x; c < n; c += blockDim.x){
    const unsigned id = cfirst[sp] + c, e0 = a0 + c * PCAP;
    chunks[3 * id] = (unsigned) sp;
    chunks[3 * id + 1] = e0;
    chunks[3 * id + 2] = min((unsigned) PCAP, a1 - e0);
  }
}

extern "C" __global__ void chunk_counts(const unsigned *start, i64 m, i64 nsup, unsigned *nch){
  const i64 sp = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(sp >= nsup) return;
  const unsigned a0 = start[min((i64) 256 * sp, m)], a1 = start[min((i64) 256 * (sp + 1), m)];
  nch[sp] = (a1 - a0 + PCAP - 1) / PCAP;
}

extern "C" __global__ void part_smem_bytes(unsigned *out){
  out[0] = sizeof(PartSmem);
}

// Bucket counts privatized in shared memory: persistent CTAs of 4 x 256 threads (one tile of TR rows per 256) keep the counts of
// the first SMEM_B buckets as 16-bit pairs (96 KB by default) and add them to cnt once at the end; higher buckets count in cnt directly. A CTA
// that sees more than 65535 entries of one bucket overflows a pair: the counts then add up to less than the valid entries (valid),
// which the caller checks (and counts that grid again with global atomics). Optionally each entry's bucket id (screening) and each
// row's and column's valid entries (ranking).
#ifndef SMEM_B
#define SMEM_B 49152
#endif
extern "C" __global__ void __launch_bounds__(1024) count_smem(KEY_ARGS, TILE_ARGS, i64 ntiles, BUCKET_ARGS, int want_ids, int want_cells,
                                                             unsigned *cnt, unsigned short *ids, u64 *row_cnt, u64 *col_cnt, u64 *valid){
  extern __shared__ unsigned sh[];
  for(int i = threadIdx.x; i < SMEM_B / 2; i += 1024) sh[i] = 0;
  __syncthreads();
  const int grp = threadIdx.x >> 8, lt = threadIdx.x & 255;
  const unsigned lane = threadIdx.x & 31;
  u64 nvalid = 0;
  for(i64 t = (i64) blockIdx.x * 4 + grp; t < ntiles; t += (i64) gridDim.x * 4){
    const i64 blk = tb[t], s = sizes[blk], st = starts[blk], off = offsets[blk], t0 = mode == 1 ? toff[blk] : 0, r = tr0[t] + lt,
              cb = tc0[t], ce = min(cb + TC, s);
    const bool in = r < s;
    unsigned rc = 0;
    for(i64 c = cb; c < ce; ++c){
      unsigned one = 0;
      if(in){
        const u64 k = entry_key(mode, F, lam, off, t0, s, st, r, c, a, b, net, c1, c2, sgn);
        unsigned short id = SKIP_ID;
        if(k){
          const i64 d = LOCATE(k);
          if(d < SMEM_B) atomicAdd(sh + (d >> 1), 1u << ((d & 1) << 4));
          else atomicAdd(cnt + d, 1u);
          one = 1;
          id = (unsigned short) d;
        }
        if(want_ids) ids[off + c * s + r] = id;
      }
      rc += one;
      if(want_cells){
        const unsigned wc = __reduce_add_sync(0xFFFFFFFFu, one);
        if(lane == 0 && wc) atomicAdd(col_cnt + st + c, (u64) wc);
      }
    }
    nvalid += rc;
    if(want_cells && in && rc) atomicAdd(row_cnt + st + r, (u64) rc);
  }
  const u64 wv = warp_sum(nvalid);
  if(lane == 0 && wv) atomicAdd(valid, wv);
  __syncthreads();
  for(int i = threadIdx.x; i < SMEM_B / 2; i += 1024){
    const unsigned w = sh[i];
    if(w & 0xFFFFu) atomicAdd(cnt + 2 * i, w & 0xFFFFu);
    if(w >> 16) atomicAdd(cnt + 2 * i + 1, w >> 16);
  }
}

// Exclusive scan of m 32-bit counts by one CTA of 1024 threads (each a run of ceil(m / 1024)); the total is checked against the
// valid entries (flag) and written to *total. Screening: start2[d] = start[d] | start[d + 1] << 32. Ranking: start[0..m] (32-bit).
__device__ __forceinline__ unsigned long long block_scan1024(unsigned long long v, unsigned long long *ws, unsigned long long *tot){
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long x = v;
  for(int o = 1; o < 32; o <<= 1){
    const unsigned long long y = __shfl_up_sync(0xFFFFFFFFu, x, o);
    if(lane >= (unsigned) o) x += y;
  }
  if(lane == 31) ws[warp] = x;
  __syncthreads();
  if(warp == 0){
    unsigned long long w = ws[lane];
    for(int o = 1; o < 32; o <<= 1){
      const unsigned long long y = __shfl_up_sync(0xFFFFFFFFu, w, o);
      if(lane >= (unsigned) o) w += y;
    }
    ws[lane] = w;
    if(lane == 31) *tot = w;
  }
  __syncthreads();
  return x - v + (warp ? ws[warp - 1] : 0ULL);
}

extern "C" __global__ void __launch_bounds__(1024) scan_counts(const unsigned *cnt, i64 m, const u64 *valid, unsigned *flag, int packed,
                                                              u64 *start2, unsigned *start, u64 *total){
  __shared__ u64 ws[32], tot;
  const i64 per = (m + 1023) / 1024, a0 = min((i64) threadIdx.x * per, m), a1 = min(a0 + per, m);
  u64 sum = 0;
  for(i64 d = a0; d < a1; ++d) sum += cnt[d];
  u64 run = block_scan1024(sum, ws, &tot);
  for(i64 d = a0; d < a1; ++d){
    const u64 nxt = run + cnt[d];
    if(packed) start2[d] = run | (nxt << 32);
    else start[d] = (unsigned) run;
    run = nxt;
  }
  if(threadIdx.x == 0){
    if(!packed) start[m] = (unsigned) tot;
    *total = tot;
    if(valid && tot != valid[0]) flag[0] = 1u;
  }
}

// Buckets by size: list 0 (up to cap0 entries), 1 (up to cap1), 2 (more: ranked by the fallback)
extern "C" __global__ void classify_buckets(const unsigned *start, i64 m, i64 cap0, i64 cap1, unsigned *lists, unsigned *nl){
  const i64 d = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(d >= m) return;
  const unsigned sz = start[d + 1] - start[d];
  if(sz == 0) return;
  const int w = sz <= cap0 ? 0 : (sz <= cap1 ? 1 : 2);
  lists[w * m + atomicAdd(nl + w, 1u)] = (unsigned) d;
}

// Ranks of the fallback's entries (min rank - 1, with their positions) added to their rows and columns
extern "C" __global__ void add_ranks(const u64 *rank, const unsigned *pos, i64 m, const i64 *sizes, const i64 *starts,
                                     const i64 *offsets, i64 nblocks, u64 *row_sum, u64 *col_sum){
  const i64 v = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(v >= m) return;
  const u64 p = pos[v];
  i64 b0 = 0;
  while(b0 + 1 < nblocks && (u64) offsets[b0 + 1] <= p) ++b0;
  const unsigned q = (unsigned) (p - (u64) offsets[b0]), sz = (unsigned) sizes[b0], jj = q / sz, ii = q - jj * sz;
  atomicAdd(row_sum + starts[b0] + ii, rank[v]);
  atomicAdd(col_sum + starts[b0] + jj, rank[v]);
}

// Each entry's bounds start[d], start[d + 1] added up per row (per thread) and per column (per warp, then per tile in shared memory)
extern "C" __global__ void bound_sums(KEY_ARGS, TILE_ARGS, BUCKET_ARGS, const u64 *start, u64 *row_lo, u64 *row_hi, u64 *row_cnt,
                                      u64 *col3){
  TILE_SETUP;
  __shared__ u64 sc[3 * TC];
  if(threadIdx.x < 3 * TC) sc[threadIdx.x] = 0;
  __syncthreads();
  u64 rl = 0, rh = 0, rc = 0;
  for(i64 c = cb; c < ce; ++c){
    u64 l = 0, h = 0, skip = 0;
    if(in){
      const u64 k = KEY(c);
      if(k){
        const i64 d = LOCATE(k);
        l = start[d];
        h = start[d + 1];
        ++rc;
      } else {
        skip = 1;
      }
    }
    rl += l;
    rh += h;
    const u64 wl = warp_sum(l), wh = warp_sum(h), ws = warp_sum(skip);
    if(LANE0){
      const int q = 3 * (int) (c - cb);
      if(wl) atomicAdd(sc + q, wl);
      if(wh) atomicAdd(sc + q + 1, wh);
      if(ws) atomicAdd(sc + q + 2, ws);
    }
  }
  __syncthreads();
  if(threadIdx.x < 3 * (ce - cb) && sc[threadIdx.x]) atomicAdd(col3 + 3 * (st + cb) + threadIdx.x, sc[threadIdx.x]);
  if(in && rc){
    atomicAdd(row_lo + st + r, rl);
    atomicAdd(row_hi + st + r, rh);
    atomicAdd(row_cnt + st + r, rc);
  }
}

// Memory mode's Lambda made on the GPU, the same integers as the core's influence_lambda (influence.h): for each stored entry (i, j)
// of a block (tiles at or above the diagonal, i <= (j | 7), i != j), F(i, j) = rc * (the sum over node m_i's hyperedges, ascending,
// of Y * Z[e, m_j]) by separate IEEE multiplies and adds in the core's order, f_ij = F(i, j) / D_j, and
// Lambda = -round_shift(fixlog52(f_ij) + fixlog52(f_ji), sh + 1). Z is held hyperedge-major (Zen[e N + node]) so the 32 lanes of a warp,
// 32 consecutive cells j of one row i, read 32 neighbouring doubles. Pass 0 (rows i, lanes j) keeps fixlog52(f_ij) at the entry's
// tile slot; pass 1 (rows j, lanes i) adds fixlog52(f_ji), keeps Lambda and the block's least and largest; lambda_write stores the
// 6-byte offsets from the block's base. The base (least - MARGIN, not the core's libm estimate) moves no key: a key adds the base back.
#define LAM_UNSET ((i64) 0x8000000000000000LL)

__device__ __forceinline__ u64 exact_div_bits(double x, double y){
  const u64 bx = (u64) __double_as_longlong(x), by = (u64) __double_as_longlong(y);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(by) && hc::div_bits(bx, by, &q)) return q;
  return (u64) __double_as_longlong(__ddiv_rn(x, y));
}

extern "C" __global__ void __launch_bounds__(256) lambda_pass(int pass, const int *cell, i64 s, i64 toff6, const i64 *nptr,
                                                              const int *nedge, const double *ny, const double *Zen, i64 N, const double *Dn,
                                                              double rc, int sh, i64 *lam, i64 *mm, unsigned *bad){
  const i64 row = blockIdx.y, other = (i64) blockIdx.x * 256 + threadIdx.x;
  // pass 0: row = i, lanes j with j >= (i & ~7); pass 1: row = j, lanes i <= (j | 7)
  const i64 lo_other = pass == 0 ? (row & ~(i64) 7) : 0, hi_other = pass == 0 ? s - 1 : min(s - 1, row | 7);
  if((i64) blockIdx.x * 256 > hi_other || (i64) blockIdx.x * 256 + 255 < lo_other) return;
  const bool want = other >= lo_other && other <= hi_other && other != row;
  const int mr = cell[row], mo = want ? cell[other] : cell[row];
  double acc = 0.0;
  for(i64 k = nptr[mr]; k < nptr[mr + 1]; ++k){
    const double z = Zen[(i64) nedge[k] * N + mo];
    acc = __dadd_rn(acc, __dmul_rn(ny[k], z));
  }
  if(!want) return;
  const double F = __dmul_rn(rc, acc);
  const double f = __longlong_as_double((long long) exact_div_bits(F, Dn[other]));
  if(!(f > 0) || !(f < 1.0 / 0.0)){
    atomicAdd(bad, 1u);
    return;
  }
  const i64 fl = hc::fixlog52_bits((u64) __double_as_longlong(f));
  const i64 i = pass == 0 ? row : other, j = pass == 0 ? other : row;
  const i64 slot = toff6 + (i64) (hc::tile_offset48(i, j) / 6);
  if(pass == 0){
    lam[slot] = fl;
    return;
  }
  const i64 v = lam[slot] + fl, sft = sh + 1;
  const i64 l = -((v + ((i64) 1 << (sft - 1))) >> sft);
  lam[slot] = l;
  atomicMin((long long *) mm, (long long) l);
  atomicMax((long long *) mm + 1, (long long) l);
}

// The 6-byte offsets of a block's n6 slots from its base into the tile words (uint16, slot k at words 3 k .. 3 k + 2); unset slots (the
// diagonal) stay 0; *wide counts offsets outside [0, 2^48)
extern "C" __global__ void lambda_write(const i64 *lam, i64 toff6, i64 n6, i64 base, unsigned short *words, unsigned *wide){
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= n6) return;
  const i64 l = lam[toff6 + k];
  if(l == LAM_UNSET) return;
  const i64 d = l - base;
  if(d < 0 || (d >> 48)) atomicAdd(wide, 1u);
  unsigned short *w = words + 3 * (toff6 + k);
  w[0] = (unsigned short) d;
  w[1] = (unsigned short) (d >> 16);
  w[2] = (unsigned short) (d >> 32);
}

// The exact kernels' within-sample block of F on the GPU, the core's fill_block (influence.h) entry for entry: F(i, j) = rc * (the sum
// over node m_i's hyperedges, ascending, of Y * Z[e, m_j]) + (r rs[m_j]) / delta[m_j] on the diagonal, by separate IEEE operations in
// the core's order. A CTA makes a tile of 32 rows x 32 columns (each warp 4 rows, lanes the columns: hyperedge-major Z, neighbouring
// reads) and writes it column-major (out[j s + i]) through shared memory, so the writes are neighbouring too.
extern "C" __global__ void __launch_bounds__(256) fill_blocks(const int *cell, i64 s, const i64 *nptr, const int *nedge, const double *ny,
                                                              const double *Zen, i64 N, const double *rs, const double *delta, double r,
                                                              double rc, double *out){
  __shared__ double tile[32][33];
  const i64 i0 = (i64) blockIdx.y * 32, j0 = (i64) blockIdx.x * 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const i64 j = j0 + lane;
  const int mj = j < s ? cell[j] : 0;
  for(int q = 0; q < 4; ++q){
    const i64 i = i0 + warp * 4 + q;
    double f = 0.0;
    if(i < s){
      const int mi = cell[i];
      double acc = 0.0;
      for(i64 k = nptr[mi]; k < nptr[mi + 1]; ++k) acc = __dadd_rn(acc, __dmul_rn(ny[k], Zen[(i64) nedge[k] * N + mj]));
      f = __dmul_rn(rc, acc);
      if(mi == mj) f = __dadd_rn(f, __longlong_as_double((long long) exact_div_bits(__dmul_rn(r, rs[mj]), delta[mj])));
    }
    tile[warp * 4 + q][lane] = f;
  }
  __syncthreads();
  for(int q = 0; q < 4; ++q){
    const int jl = warp * 4 + q;
    const i64 jj = j0 + jl, ii = i0 + lane;
    if(jj < s && ii < s) out[jj * s + ii] = tile[lane][jl];
  }
}

// The bounds of many grids from their integer sums, divided as the CPU divides them (hypercom-py screen_cpu.write_bounds: count x (K - 1)
// as a double product, then one IEEE division), cell by cell in the given order: out[q][o G + k] for bound q (sender lo, sender hi,
// receiver lo, receiver hi) of the cell order[o] in grid k. Sums below 2^53, so their doubles are exact.
extern "C" __global__ void finish_bounds(const u64 *rows, const u64 *col3, const u64 *K, const i64 *sizes, const i64 *row_sample,
                                         const i64 *order, i64 G, i64 n, double *out){
  const i64 t = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= n * G) return;
  const i64 o = t / G, k = t - o * G, c = order[o];
  const u64 *rk = rows + 3 * n * k, *ck = col3 + 3 * n * k;
  const double denom = __dadd_rn((double) K[k], -1.0);
  const i64 rc = (i64) rk[2 * n + c], cc = sizes[row_sample[c]] - (i64) ck[3 * c + 2];
  const double d1 = __dmul_rn((double) rc, denom), d2 = __dmul_rn((double) cc, denom);
  out[t] = __ddiv_rn((double) (i64) rk[c], d1);
  out[n * G + t] = __ddiv_rn((double) ((i64) rk[n + c] - rc), d1);
  out[2 * n * G + t] = __ddiv_rn((double) (i64) ck[3 * c], d2);
  out[3 * n * G + t] = __ddiv_rn((double) ((i64) ck[3 * c + 1] - cc), d2);
}

// The scores of many grids from their rank sums (rank_mean: sum / (count x (K - 1))), in the given cell order: out[0] sender, out[1]
// receiver, [o G + k]
extern "C" __global__ void finish_scores(const u64 *sums, const u64 *K, const i64 *order, i64 G, i64 n, double *out){
  const i64 t = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= n * G) return;
  const i64 o = t / G, k = t - o * G, c = order[o];
  const u64 *s4 = sums + 4 * n * k;
  const double denom = __dadd_rn((double) K[k], -1.0);
  out[t] = __ddiv_rn((double) (i64) s4[c], __dmul_rn((double) (i64) s4[n + c], denom));
  out[n * G + t] = __ddiv_rn((double) (i64) s4[2 * n + c], __dmul_rn((double) (i64) s4[3 * n + c], denom));
}
