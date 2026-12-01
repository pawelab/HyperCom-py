// gpu/sweep.cuh: grid kernels for layouts larger than the GPU (CUDA, compiled at run time by NVRTC in the Python port; R never compiles
// it). The values every grid shares, F's within-sample blocks (exact) or Lambda's tiles (memory mode), are cut into chunks: a panel of
// whole columns of one block (F, column-major), or a run of whole tile columns of one block (Lambda, 8 x 8 tiles at or above the
// diagonal). A chunk lives on the GPU or is copied from pinned host memory while the one before is worked on. Each CTA loads one region
// of TR rows x TC columns of its chunk into shared memory and then works through a batch of grids, so the shared values are read once
// per batch. A Lambda slot (i, j) above the diagonal tiles holds the value of entries (i, j) and (j, i): both keys come from one read.
// The keys, bucket table, counts and sums are those of grid.cuh and the CPU kernels (keys.h), so the integer sums are the same.
#include "hypercom/keys.h"
typedef unsigned long long u64;
typedef long long i64;
#define STR 128
#define STC 32
#define SKEY_SIGN 0x8000000000000000ULL
#define MM_STRIDE 65536

#ifndef INTDIV
#define INTDIV 1
#endif
__device__ __forceinline__ u64 sw_quot_bits(double a, double b, double f){
  const double x = __dmul_rn(a, b);
#if INTDIV
  const u64 bx = (u64) __double_as_longlong(x), bf = (u64) __double_as_longlong(f);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(bf) && hc::div_bits(bx, bf, &q)) return q;
#endif
  return (u64) __double_as_longlong(__ddiv_rn(x, f));
}

// The bucket table of grid g: params (lo, cshift, mask, ncoarse, nb) and the coarse cells' base and shift, rows of 4096
struct Tables {
  const u64 *params, *cell_base, *cell_shift;
};

__device__ __forceinline__ i64 sw_locate(const Tables &t, int g, u64 key){
  const u64 *p = t.params + 5 * (i64) g, *cb = t.cell_base + 4096 * (i64) g, *cs = t.cell_shift + 4096 * (i64) g;
  return (i64) hc::bucket_of(key, p[0], (int) p[1], p[2], p[3], p[4], [&](u64 c, u64 &base, u64 &shift){
    base = cb[c];
    shift = cs[c];
  });
}

// What makes grid g's keys: memory mode key = c1[i] + c2[j] + sgn Lambda[i, j] (Lambda in full, so c2 holds no base); exact key =
// the order of (a[i] b[j]) / F[i, j], or of F itself for the network grid
struct Grids {
  int G;
  i64 n;
  const i64 *c1, *c2, *sgn;
  const double *a, *b;
  const int *net;
};

__device__ __forceinline__ u64 key_l(const Grids &q, int g, i64 ri, i64 cj, i64 v){
  return ((u64) (q.c1[g * q.n + ri] + q.c2[g * q.n + cj] + q.sgn[g] * v)) ^ SKEY_SIGN;
}

__device__ __forceinline__ u64 key_f(const Grids &q, int g, i64 ri, i64 cj, double f){
  const u64 u = q.net[g] ? (u64) __double_as_longlong(f) : sw_quot_bits(q.a[g * q.n + ri], q.b[g * q.n + cj], f);
  return zero_or_nan(u) ? 0ULL : flip_key(u);
}

// A chunk and its regions: block size s and first cell st; F: columns [c0, c1) of the block, column-major; Lambda: tile columns
// [J0, J1) (columns [8 J0, min(8 J1, s))), words from the first slot of tile column J0, values = cbase + the 48-bit slot. Region k
// covers rows r0[k] .. + STR and columns cc[k] .. + STC (block coordinates).
struct Chunk {
  const double *F;
  const unsigned short *words;
  i64 s, st, c0, c1, J0, cbase;
  const int *r0, *cc;
};

// The region's values into shared memory, column by column (v[jl * STR + il]); Lambda entries below the diagonal tiles are left unset
template <bool LAM>
__device__ __forceinline__ void load_region(const Chunk &ch, i64 r0, i64 cc, i64 *v){
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2;
  for(int q = threadIdx.x; q < STR * STC; q += blockDim.x){
    const i64 il = q % STR, jl = q / STR, i = r0 + il, j = cc + jl;
    i64 x = 0;
    if(i < ch.s && j < ch.c1){
      if(LAM){
        const i64 I = i >> 3, J = j >> 3;
        if(I <= J){
          const i64 w = 3 * (64 * (J * (J + 1) / 2 + I - S0) + 8 * (j & 7) + (i & 7));
          x = ch.cbase + ((i64) ch.words[w] | ((i64) ch.words[w + 1] << 16) | ((i64) ch.words[w + 2] << 32));
        }
      } else {
        x = __double_as_longlong(ch.F[(j - ch.c0) * ch.s + i]);
      }
    }
    v[jl * STR + il] = x;
  }
}

// The keys of entry (i, j) of the region: direct (row i, column j) and, for Lambda above the diagonal tiles, mirror (row j, column i);
// 0 for none or skipped
template <bool LAM>
__device__ __forceinline__ void entry_keys(const Chunk &ch, const Grids &q, int g, i64 i, i64 j, i64 x, u64 &kd, u64 &km){
  kd = 0;
  km = 0;
  if(i >= ch.s || j >= ch.c1 || i == j) return;
  if(LAM){
    if((i >> 3) > (j >> 3)) return;
    kd = key_l(q, g, ch.st + i, ch.st + j, x);
    if((i >> 3) < (j >> 3)) km = key_l(q, g, ch.st + j, ch.st + i, x);
  } else {
    kd = key_f(q, g, ch.st + i, ch.st + j, __longlong_as_double(x));
  }
}

__device__ __forceinline__ u64 sw_warp_sum(u64 v){
  for(int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

// Pass 1 of screening and ranking: each grid's keys counted per bucket (cnt[g * MM_STRIDE + d]); with cells, each row's and column's
// valid entries (rc / cc[g * n + cell])
template <bool LAM>
__device__ void count_body(const Chunk &ch, const Grids &q, const Tables &t, u64 *cnt, int cells, u64 *rcnt, u64 *ccnt){
  extern __shared__ i64 v[];
  __shared__ u64 col_d[STC], row_m[STC];
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  const unsigned lane = threadIdx.x & 31;
  for(int g = 0; g < q.G; ++g){
    if(cells && threadIdx.x < STC){
      col_d[threadIdx.x] = 0;
      row_m[threadIdx.x] = 0;
    }
    __syncthreads();
    u64 rd = 0, cm = 0;
    for(int jl = 0; jl < STC; ++jl){
      u64 kd, km;
      entry_keys<LAM>(ch, q, g, i, cc + jl, v[jl * STR + il], kd, km);
      if(kd) atomicAdd(cnt + (i64) g * MM_STRIDE + sw_locate(t, g, kd), 1ULL);
      if(km) atomicAdd(cnt + (i64) g * MM_STRIDE + sw_locate(t, g, km), 1ULL);
      if(cells){
        rd += kd != 0;
        cm += km != 0;
        const u64 wd = sw_warp_sum(kd != 0), wm = sw_warp_sum(km != 0);
        if(lane == 0){
          if(wd) atomicAdd(col_d + jl, wd);
          if(wm) atomicAdd(row_m + jl, wm);
        }
      }
    }
    if(cells){
      __syncthreads();
      if(threadIdx.x < STC && cc + threadIdx.x < ch.c1){
        const i64 j = ch.st + cc + threadIdx.x;
        if(col_d[threadIdx.x]) atomicAdd(ccnt + g * q.n + j, col_d[threadIdx.x]);
        if(row_m[threadIdx.x]) atomicAdd(rcnt + g * q.n + j, row_m[threadIdx.x]);
      }
      if(i < ch.s){
        if(rd) atomicAdd(rcnt + g * q.n + ch.st + i, rd);
        if(cm) atomicAdd(ccnt + g * q.n + ch.st + i, cm);
      }
    }
  }
}

#define CHUNK_ARGS const double *F, const unsigned short *words, i64 s, i64 st, i64 c0, i64 c1, i64 J0, i64 cbase, const int *r0, \
                   const int *cc
#define GRID_ARGS int G, i64 n, const i64 *c1v, const i64 *c2v, const i64 *sgn, const double *av, const double *bv, const int *net
#define TABLE_ARGS const u64 *params, const u64 *cell_base, const u64 *cell_shift
#define MAKE_CHUNK Chunk ch{F, words, s, st, c0, c1, J0, cbase, r0, cc}
#define MAKE_GRIDS Grids q{G, n, c1v, c2v, sgn, av, bv, net}
#define MAKE_TABLES Tables t{params, cell_base, cell_shift}

extern "C" __global__ void __launch_bounds__(STR) sweep_count_l(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, u64 *cnt, int cells, u64 *rcnt,
                                                                u64 *ccnt){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  count_body<true>(ch, q, t, cnt, cells, rcnt, ccnt);
}

extern "C" __global__ void __launch_bounds__(STR) sweep_count_f(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, u64 *cnt, int cells, u64 *rcnt,
                                                                u64 *ccnt){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  count_body<false>(ch, q, t, cnt, cells, rcnt, ccnt);
}

// Pass 2 of screening: each valid entry's bucket bounds start[d], start[d + 1] (start = g * (MM_STRIDE + 1) + d) added per row (rows:
// lo, hi, valid count; g * 3 n) and per column (col3: lo, hi, skipped; g * 3 n), as grid.cuh's bound_sums
template <bool LAM>
__device__ void bounds_body(const Chunk &ch, const Grids &q, const Tables &t, const u64 *start, u64 *rows, u64 *col3){
  extern __shared__ i64 v[];
  __shared__ u64 sd[3 * STC], sm[3 * STC];
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  const unsigned lane = threadIdx.x & 31;
  for(int g = 0; g < q.G; ++g){
    const u64 *S = start + (i64) g * (MM_STRIDE + 1);
    if(threadIdx.x < 3 * STC){
      sd[threadIdx.x] = 0;
      sm[threadIdx.x] = 0;
    }
    __syncthreads();
    u64 dl = 0, dh = 0, dc = 0, ml = 0, mh = 0;
    for(int jl = 0; jl < STC; ++jl){
      const i64 j = cc + jl;
      u64 kd, km;
      entry_keys<LAM>(ch, q, g, i, j, v[jl * STR + il], kd, km);
      u64 l = 0, h = 0, skip = 0, lm = 0, hm = 0, one_m = 0;
      const bool dom = i < ch.s && j < ch.c1 && (!LAM || (i >> 3) <= (j >> 3));
      if(kd){
        const i64 d = sw_locate(t, g, kd);
        l = S[d];
        h = S[d + 1];
        ++dc;
      } else if(dom){
        skip = 1;
      }
      if(km){
        const i64 d = sw_locate(t, g, km);
        lm = S[d];
        hm = S[d + 1];
        one_m = 1;
      }
      dl += l;
      dh += h;
      ml += lm;
      mh += hm;
      const u64 wl = sw_warp_sum(l), wh = sw_warp_sum(h), ws = sw_warp_sum(skip);
      const u64 xl = sw_warp_sum(lm), xh = sw_warp_sum(hm), xc = sw_warp_sum(one_m);
      if(lane == 0){
        if(wl) atomicAdd(sd + 3 * jl, wl);
        if(wh) atomicAdd(sd + 3 * jl + 1, wh);
        if(ws) atomicAdd(sd + 3 * jl + 2, ws);
        if(xl) atomicAdd(sm + 3 * jl, xl);
        if(xh) atomicAdd(sm + 3 * jl + 1, xh);
        if(xc) atomicAdd(sm + 3 * jl + 2, xc);
      }
    }
    __syncthreads();
    u64 *rg = rows + (i64) g * 3 * q.n, *cg = col3 + (i64) g * 3 * q.n;
    if(threadIdx.x < 3 * STC){
      const int jl = threadIdx.x / 3, k = threadIdx.x % 3;
      if(cc + jl < ch.c1){
        const i64 j = ch.st + cc + jl;
        if(sd[threadIdx.x]) atomicAdd(cg + 3 * j + k, sd[threadIdx.x]);
        if(sm[threadIdx.x]) atomicAdd(rg + (i64) k * q.n + j, sm[threadIdx.x]);
      }
    }
    if(i < ch.s){
      const i64 ci = ch.st + i;
      if(dc){
        atomicAdd(rg + ci, dl);
        atomicAdd(rg + q.n + ci, dh);
        atomicAdd(rg + 2 * q.n + ci, dc);
      }
      if(ml) atomicAdd(cg + 3 * ci, ml);
      if(mh) atomicAdd(cg + 3 * ci + 1, mh);
    }
    __syncthreads();
  }
}

// Screening with a packed table (cellw: base | shift << 16 per coarse cell, 16 KB per grid), 32-bit counts and the buckets' bounds as
// one 16-byte pair (S2[d] = start[d], start[d + 1]). The count sweep also counts each grid's valid entries (valid[g]); counts that
// wrapped (a bucket of 2^32 keys or more) add up to less, and the caller counts that grid again with sweep_count.
__device__ __forceinline__ i64 sw_locate_w(const u64 *params, const unsigned *cellw, int g, u64 key){
  const u64 *p = params + 5 * (i64) g;
  if(key < p[0]) return 0;
  const u64 x = key - p[0], c = x >> (int) p[1];
  if(c >= p[3]) return (i64) p[4] + 1;
  const unsigned w = cellw[4096 * (i64) g + c];
  return (i64) ((w & 0xFFFFu) + ((x & p[2]) >> (w >> 16)));
}

template <bool LAM>
__device__ void count32_body(const Chunk &ch, const Grids &q, const u64 *params, const unsigned *cellw, unsigned *cnt, u64 *valid){
  extern __shared__ i64 v[];
  __shared__ unsigned nv;
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  for(int g = 0; g < q.G; ++g){
    if(threadIdx.x == 0) nv = 0;
    __syncthreads();
    unsigned mine = 0;
    unsigned *cg = cnt + (i64) g * MM_STRIDE;
    for(int jl = 0; jl < STC; ++jl){
      u64 kd, km;
      entry_keys<LAM>(ch, q, g, i, cc + jl, v[jl * STR + il], kd, km);
      if(kd){
        atomicAdd(cg + sw_locate_w(params, cellw, g, kd), 1u);
        ++mine;
      }
      if(km){
        atomicAdd(cg + sw_locate_w(params, cellw, g, km), 1u);
        ++mine;
      }
    }
    const unsigned w = __reduce_add_sync(0xFFFFFFFFu, mine);
    if((threadIdx.x & 31) == 0 && w) atomicAdd(&nv, w);
    __syncthreads();
    if(threadIdx.x == 0 && nv) atomicAdd(valid + g, (u64) nv);
  }
}

extern "C" __global__ void __launch_bounds__(STR) sweep_count32_l(CHUNK_ARGS, GRID_ARGS, const u64 *params, const unsigned *cellw,
                                                                  unsigned *cnt, u64 *valid){
  MAKE_CHUNK;
  MAKE_GRIDS;
  count32_body<true>(ch, q, params, cellw, cnt, valid);
}

extern "C" __global__ void __launch_bounds__(STR) sweep_count32_f(CHUNK_ARGS, GRID_ARGS, const u64 *params, const unsigned *cellw,
                                                                  unsigned *cnt, u64 *valid){
  MAKE_CHUNK;
  MAKE_GRIDS;
  count32_body<false>(ch, q, params, cellw, cnt, valid);
}

template <bool LAM>
__device__ void bounds2_body(const Chunk &ch, const Grids &q, const u64 *params, const unsigned *cellw, const ulonglong2 *S2, u64 *rows,
                             u64 *col3){
  extern __shared__ i64 v[];
  __shared__ u64 sd[3 * STC], sm[3 * STC];
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  const unsigned lane = threadIdx.x & 31;
  for(int g = 0; g < q.G; ++g){
    const ulonglong2 *S = S2 + (i64) g * MM_STRIDE;
    if(threadIdx.x < 3 * STC){
      sd[threadIdx.x] = 0;
      sm[threadIdx.x] = 0;
    }
    __syncthreads();
    u64 dl = 0, dh = 0, dc = 0, ml = 0, mh = 0;
    for(int jl = 0; jl < STC; ++jl){
      const i64 j = cc + jl;
      u64 kd, km;
      entry_keys<LAM>(ch, q, g, i, j, v[jl * STR + il], kd, km);
      u64 l = 0, h = 0, skip = 0, lm = 0, hm = 0, one_m = 0;
      const bool dom = i < ch.s && j < ch.c1 && (!LAM || (i >> 3) <= (j >> 3));
      if(kd){
        const ulonglong2 b = S[sw_locate_w(params, cellw, g, kd)];
        l = b.x;
        h = b.y;
        ++dc;
      } else if(dom){
        skip = 1;
      }
      if(km){
        const ulonglong2 b = S[sw_locate_w(params, cellw, g, km)];
        lm = b.x;
        hm = b.y;
        one_m = 1;
      }
      dl += l;
      dh += h;
      ml += lm;
      mh += hm;
      const u64 wl = sw_warp_sum(l), wh = sw_warp_sum(h), ws = sw_warp_sum(skip);
      const u64 xl = sw_warp_sum(lm), xh = sw_warp_sum(hm), xc = sw_warp_sum(one_m);
      if(lane == 0){
        if(wl) atomicAdd(sd + 3 * jl, wl);
        if(wh) atomicAdd(sd + 3 * jl + 1, wh);
        if(ws) atomicAdd(sd + 3 * jl + 2, ws);
        if(xl) atomicAdd(sm + 3 * jl, xl);
        if(xh) atomicAdd(sm + 3 * jl + 1, xh);
        if(xc) atomicAdd(sm + 3 * jl + 2, xc);
      }
    }
    __syncthreads();
    u64 *rg = rows + (i64) g * 3 * q.n, *cg = col3 + (i64) g * 3 * q.n;
    if(threadIdx.x < 3 * STC){
      const int jl = threadIdx.x / 3, k = threadIdx.x % 3;
      if(cc + jl < ch.c1){
        const i64 j = ch.st + cc + jl;
        if(sd[threadIdx.x]) atomicAdd(cg + 3 * j + k, sd[threadIdx.x]);
        if(sm[threadIdx.x]) atomicAdd(rg + (i64) k * q.n + j, sm[threadIdx.x]);
      }
    }
    if(i < ch.s){
      const i64 ci = ch.st + i;
      if(dc){
        atomicAdd(rg + ci, dl);
        atomicAdd(rg + q.n + ci, dh);
        atomicAdd(rg + 2 * q.n + ci, dc);
      }
      if(ml) atomicAdd(cg + 3 * ci, ml);
      if(mh) atomicAdd(cg + 3 * ci + 1, mh);
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(STR) sweep_bounds2_l(CHUNK_ARGS, GRID_ARGS, const u64 *params, const unsigned *cellw,
                                                                  const ulonglong2 *S2, u64 *rows, u64 *col3){
  MAKE_CHUNK;
  MAKE_GRIDS;
  bounds2_body<true>(ch, q, params, cellw, S2, rows, col3);
}

extern "C" __global__ void __launch_bounds__(STR) sweep_bounds2_f(CHUNK_ARGS, GRID_ARGS, const u64 *params, const unsigned *cellw,
                                                                  const ulonglong2 *S2, u64 *rows, u64 *col3){
  MAKE_CHUNK;
  MAKE_GRIDS;
  bounds2_body<false>(ch, q, params, cellw, S2, rows, col3);
}

// Memory-mode screening with each grid's table and key parts in registers, and no counts of valid or skipped entries: a memory-mode
// key is never 0 (A, B > 0, Lambda finite), so only the diagonal is skipped, and those counts are known (s - 1 per row, 1 per column);
// the caller writes them. Bound sums are added per warp in 24-bit halves by __reduce_add_sync (bounds below 2^40).
struct LTab {
  u64 lo, mask, ncoarse, nb;
  int cshift;
  const unsigned *cw;
};

__device__ __forceinline__ LTab ltab(const u64 *params, const unsigned *cellw, int g){
  const u64 *p = params + 5 * (i64) g;
  return LTab{p[0], p[2], p[3], p[4], (int) p[1], cellw + 4096 * (i64) g};
}

__device__ __forceinline__ unsigned lt_locate(const LTab &t, u64 key){
  if(key < t.lo) return 0;
  const u64 x = key - t.lo, c = x >> t.cshift;
  if(c >= t.ncoarse) return (unsigned) t.nb + 1;
  const unsigned w = __ldg(t.cw + c);
  return (w & 0xFFFFu) + (unsigned) ((x & t.mask) >> (w >> 16));
}

__device__ __forceinline__ u64 redux40(u64 x){
  const unsigned a = __reduce_add_sync(0xFFFFFFFFu, (unsigned) (x & 0xFFFFFFu)), b = __reduce_add_sync(0xFFFFFFFFu, (unsigned) (x >> 24));
  return ((u64) b << 24) + a;
}

extern "C" __global__ void __launch_bounds__(STR) screen_count_l(CHUNK_ARGS, int G, i64 n, const i64 *__restrict__ c1v,
                                                                 const i64 *__restrict__ c2v, const i64 *__restrict__ sgnv,
                                                                 const u64 *__restrict__ params, const unsigned *__restrict__ cellw,
                                                                 unsigned *cnt){
  MAKE_CHUNK;
  extern __shared__ i64 v[];
  const i64 q0 = ch.r0[blockIdx.x], qc = ch.cc[blockIdx.x];
  load_region<true>(ch, q0, qc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = q0 + il;
  if(i >= ch.s) return;
  const i64 I = i >> 3;
  const int jn = (int) min((i64) STC, ch.c1 - qc);
  for(int g = 0; g < G; ++g){
    const LTab t = ltab(params, cellw, g);
    unsigned *cg = cnt + (i64) g * MM_STRIDE;
    const i64 *c1 = c1v + g * n + ch.st, *c2 = c2v + g * n + ch.st, sg = sgnv[g];
    const i64 c1i = c1[i], c2i = c2[i];
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      if(I > J || i == j) continue;
      const i64 x = sg * v[jl * STR + il];
      atomicAdd(cg + lt_locate(t, ((u64) (c1i + c2[j] + x)) ^ SKEY_SIGN), 1u);
      if(I < J) atomicAdd(cg + lt_locate(t, ((u64) (c1[j] + c2i + x)) ^ SKEY_SIGN), 1u);
    }
  }
}

extern "C" __global__ void __launch_bounds__(STR) screen_bounds_l(CHUNK_ARGS, int G, i64 n, const i64 *__restrict__ c1v,
                                                                  const i64 *__restrict__ c2v, const i64 *__restrict__ sgnv,
                                                                  const u64 *__restrict__ params, const unsigned *__restrict__ cellw,
                                                                  const ulonglong2 *__restrict__ S2, u64 *rows, u64 *col3){
  MAKE_CHUNK;
  extern __shared__ i64 v[];
  __shared__ u64 sd[2 * STC], sm[2 * STC];
  const i64 q0 = ch.r0[blockIdx.x], qc = ch.cc[blockIdx.x];
  load_region<true>(ch, q0, qc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = q0 + il;
  const bool in = i < ch.s;
  const i64 I = i >> 3;
  const unsigned lane = threadIdx.x & 31;
  const int jn = (int) min((i64) STC, ch.c1 - qc);
  for(int g = 0; g < G; ++g){
    const LTab t = ltab(params, cellw, g);
    const ulonglong2 *S = S2 + (i64) g * MM_STRIDE;
    const i64 *c1 = c1v + g * n + ch.st, *c2 = c2v + g * n + ch.st, sg = sgnv[g];
    const i64 c1i = in ? c1[i] : 0, c2i = in ? c2[i] : 0;
    if(threadIdx.x < 2 * STC){
      sd[threadIdx.x] = 0;
      sm[threadIdx.x] = 0;
    }
    __syncthreads();
    u64 dl = 0, dh = 0, ml = 0, mh = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      u64 l = 0, h = 0, lm = 0, hm = 0;
      if(in && I <= J && i != j){
        const i64 x = sg * v[jl * STR + il];
        const ulonglong2 b = S[lt_locate(t, ((u64) (c1i + c2[j] + x)) ^ SKEY_SIGN)];
        l = b.x;
        h = b.y;
        if(I < J){
          const ulonglong2 e = S[lt_locate(t, ((u64) (c1[j] + c2i + x)) ^ SKEY_SIGN)];
          lm = e.x;
          hm = e.y;
        }
      }
      dl += l;
      dh += h;
      ml += lm;
      mh += hm;
      const u64 wl = redux40(l), wh = redux40(h), xl = redux40(lm), xh = redux40(hm);
      if(lane == 0){
        if(wl) atomicAdd(sd + 2 * jl, wl);
        if(wh) atomicAdd(sd + 2 * jl + 1, wh);
        if(xl) atomicAdd(sm + 2 * jl, xl);
        if(xh) atomicAdd(sm + 2 * jl + 1, xh);
      }
    }
    __syncthreads();
    u64 *rg = rows + (i64) g * 3 * n, *cg = col3 + (i64) g * 3 * n;
    if(threadIdx.x < 2 * STC){
      const int jl = threadIdx.x >> 1, k = threadIdx.x & 1;
      if(jl < jn){
        const i64 j = ch.st + qc + jl;
        if(sd[threadIdx.x]) atomicAdd(cg + 3 * j + k, sd[threadIdx.x]);
        if(sm[threadIdx.x]) atomicAdd(rg + (i64) k * n + j, sm[threadIdx.x]);
      }
    }
    if(in){
      const i64 ci = ch.st + i;
      if(dl) atomicAdd(rg + ci, dl);
      if(dh) atomicAdd(rg + n + ci, dh);
      if(ml) atomicAdd(cg + 3 * ci, ml);
      if(mh) atomicAdd(cg + 3 * ci + 1, mh);
    }
    __syncthreads();
  }
}

// Memory-mode screening, one grid per CTA: a launch covers regions [reg0, reg0 + nreg) of a chunk (a slice that stays in the L2
// cache), CTA b works for grid b / k on every k-th group of S4_LANES regions, so the batch's grids read the slice from the cache; the
// counts go to a shared-memory histogram (the first S4_SMB buckets; the rest to cnt) added to cnt once per CTA. Values are read from the
// chunk's words directly.
#define S4_LANES 4
#define S4_THREADS (S4_LANES * STR)
#ifndef S4_SMB
#define S4_SMB 24576
#endif

__device__ __forceinline__ i64 lam_at(const Chunk &ch, i64 S0, i64 i, i64 j){
  const i64 I = i >> 3, J = j >> 3;
  const i64 w = 3 * (64 * (J * (J + 1) / 2 + I - S0) + 8 * (j & 7) + (i & 7));
  return ch.cbase + ((i64) ch.words[w] | ((i64) ch.words[w + 1] << 16) | ((i64) ch.words[w + 2] << 32));
}

#define S4_GRID_ARGS i64 reg0, i64 nreg, int k, int G, i64 n, const i64 *__restrict__ c1v, const i64 *__restrict__ c2v, \
                     const i64 *__restrict__ sgnv, const u64 *__restrict__ params, const unsigned *__restrict__ cellw

extern "C" __global__ void __launch_bounds__(S4_THREADS) screen4_count_l(CHUNK_ARGS, S4_GRID_ARGS, unsigned *cnt){
  MAKE_CHUNK;
  extern __shared__ unsigned hist[];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  for(int q = threadIdx.x; q < S4_SMB; q += blockDim.x) hist[q] = 0;
  __syncthreads();
  const LTab t = ltab(params, cellw, g);
  unsigned *cg = cnt + (i64) g * MM_STRIDE;
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  for(i64 r = reg0 + (i64) part * S4_LANES + lr; r < end; r += (i64) k * S4_LANES){
    const i64 q0 = ch.r0[r], qc = ch.cc[r], i = q0 + il;
    if(i >= ch.s) continue;
    const i64 I = i >> 3, c1i = p1[i], c2i = p2[i];
    const int jn = (int) min((i64) STC, ch.c1 - qc);
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      if(I > J || i == j) continue;
      const i64 x = sg * lam_at(ch, S0, i, j);
      const unsigned d = lt_locate(t, ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN);
      if(d < S4_SMB) atomicAdd(hist + d, 1u);
      else atomicAdd(cg + d, 1u);
      if(I < J){
        const unsigned e = lt_locate(t, ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN);
        if(e < S4_SMB) atomicAdd(hist + e, 1u);
        else atomicAdd(cg + e, 1u);
      }
    }
  }
  __syncthreads();
  for(int q = threadIdx.x; q < S4_SMB; q += blockDim.x){
    if(hist[q]) atomicAdd(cg + q, hist[q]);
  }
}

// screen4_count_l with 1024 threads (8 regions at once) and 16-bit counters in pairs (the first S5_SMB buckets, 96 KB by default): a counter
// that passes 65535 changes the grid's total, which the caller checks (and counts that batch again in 64 bits)
#define S5_LANES 8
#ifndef S5_SMB
#define S5_SMB 49152
#endif
// Add one to bucket d's 16-bit counter (pairs in 32-bit words); an add that wraps it (it held 65535) took a carry into the next
// counter (low half) or lost it (high half): the carry is taken back and the 65536 added to the bucket's global count
__device__ __forceinline__ void hist16_add(unsigned *hist, unsigned *cg, unsigned d){
  const unsigned sh = (d & 1) << 4, old = atomicAdd(hist + (d >> 1), 1u << sh);
  if(((old >> sh) & 0xFFFFu) == 0xFFFFu){
    if(sh == 0) atomicSub(hist + (d >> 1), 1u << 16);
    atomicAdd(cg + d, 65536u);
  }
}
extern "C" __global__ void __launch_bounds__(S5_LANES * STR) screen5_count_l(CHUNK_ARGS, S4_GRID_ARGS, unsigned *cnt){
  MAKE_CHUNK;
  extern __shared__ unsigned hist[];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  for(int q = threadIdx.x; q < S5_SMB / 2; q += blockDim.x) hist[q] = 0;
  __syncthreads();
  const LTab t = ltab(params, cellw, g);
  unsigned *cg = cnt + (i64) g * MM_STRIDE;
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  for(i64 r = reg0 + (i64) part * S5_LANES + lr; r < end; r += (i64) k * S5_LANES){
    const i64 q0 = ch.r0[r], qc = ch.cc[r], i = q0 + il;
    if(i >= ch.s) continue;
    const i64 I = i >> 3, c1i = p1[i], c2i = p2[i];
    const int jn = (int) min((i64) STC, ch.c1 - qc);
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      if(I > J || i == j) continue;
      const i64 x = sg * lam_at(ch, S0, i, j);
      const unsigned d = lt_locate(t, ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN);
      if(d < S5_SMB) hist16_add(hist, cg, d);
      else atomicAdd(cg + d, 1u);
      if(I < J){
        const unsigned e = lt_locate(t, ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN);
        if(e < S5_SMB) hist16_add(hist, cg, e);
        else atomicAdd(cg + e, 1u);
      }
    }
  }
  __syncthreads();
  for(int q = threadIdx.x; q < S5_SMB / 2; q += blockDim.x){
    const unsigned w = hist[q];
    if(w & 0xFFFFu) atomicAdd(cg + 2 * q, w & 0xFFFFu);
    if(w >> 16) atomicAdd(cg + 2 * q + 1, w >> 16);
  }
}

// screen4_bounds_l with each grid's bucket starts in two levels, so a CTA's table stays in its multiprocessor's L1: start[d] =
// sbase[g][d >> 8] (64-bit) + soff[g][d] (32-bit; the caller checks every group of 256 buckets spans less than 2^32), 1024 threads
#define S6_LANES 8
__device__ __forceinline__ u64 s_at(const u64 *__restrict__ sb, const unsigned *__restrict__ so, unsigned d){
  return __ldg(sb + (d >> 8)) + __ldg(so + d);
}

extern "C" __global__ void __launch_bounds__(S6_LANES * STR) screen6_bounds_l(CHUNK_ARGS, S4_GRID_ARGS, const u64 *__restrict__ sbase,
                                                                              const unsigned *__restrict__ soff, u64 *rows, u64 *col3){
  MAKE_CHUNK;
  __shared__ u64 sd[S6_LANES][2 * STC], sm[S6_LANES][2 * STC];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const LTab t = ltab(params, cellw, g);
  const u64 *sb = sbase + (i64) g * (MM_STRIDE / 256 + 1);
  const unsigned *so = soff + (i64) g * (MM_STRIDE + 1);
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  u64 *rg = rows + (i64) g * 3 * n, *cgp = col3 + (i64) g * 3 * n;
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31;
  for(i64 rb = reg0 + (i64) part * S6_LANES; rb < end; rb += (i64) k * S6_LANES){
    const i64 r = rb + lr;
    const bool reg = r < end;
    if(il < 2 * STC){
      sd[lr][il] = 0;
      sm[lr][il] = 0;
    }
    __syncthreads();
    i64 q0 = 0, qc = 0, i = 0;
    int jn = 0;
    if(reg){
      q0 = ch.r0[r];
      qc = ch.cc[r];
      i = q0 + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = reg && i < ch.s;
    const i64 I = i >> 3, c1i = in ? p1[i] : 0, c2i = in ? p2[i] : 0;
    u64 dl = 0, dh = 0, ml = 0, mh = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      u64 l = 0, h = 0, lm = 0, hm = 0;
      if(in && I <= J && i != j){
        const i64 x = sg * lam_at(ch, S0, i, j);
        const unsigned d = lt_locate(t, ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN);
        l = s_at(sb, so, d);
        h = s_at(sb, so, d + 1);
        if(I < J){
          const unsigned e = lt_locate(t, ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN);
          lm = s_at(sb, so, e);
          hm = s_at(sb, so, e + 1);
        }
      }
      dl += l;
      dh += h;
      ml += lm;
      mh += hm;
      const u64 wl = redux40(l), wh = redux40(h), xl = redux40(lm), xh = redux40(hm);
      if(lane == 0){
        if(wl) atomicAdd(&sd[lr][2 * jl], wl);
        if(wh) atomicAdd(&sd[lr][2 * jl + 1], wh);
        if(xl) atomicAdd(&sm[lr][2 * jl], xl);
        if(xh) atomicAdd(&sm[lr][2 * jl + 1], xh);
      }
    }
    __syncthreads();
    if(il < 2 * STC){
      const int jl = il >> 1, kk = il & 1;
      if(jl < jn){
        const i64 j = ch.st + qc + jl;
        if(sd[lr][il]) atomicAdd(cgp + 3 * j + kk, sd[lr][il]);
        if(sm[lr][il]) atomicAdd(rg + (i64) kk * n + j, sm[lr][il]);
      }
    }
    if(in){
      const i64 ci = ch.st + i;
      if(dl) atomicAdd(rg + ci, dl);
      if(dh) atomicAdd(rg + n + ci, dh);
      if(ml) atomicAdd(cgp + 3 * ci, ml);
      if(mh) atomicAdd(cgp + 3 * ci + 1, mh);
    }
    __syncthreads();
  }
}

// Exact-mode screening as screen5_count_l / screen6_bounds_l: one grid per CTA over slices, F read from the chunk's panel directly
// (column-major, a warp reads 32 rows of one column), key = the order of (a[i] b[j]) / F[i, j] (F's bits for the network grid). An
// exact key can be 0 (skipped: a or b zero, F zero or NaN), so the count also counts each grid's valid entries (valid[g], for the
// caller's total check) and the bounds each row's valid and each column's skipped entries (the diagonal counts as skipped), as
// bounds2_body does.
#define SF_GRID_ARGS i64 reg0, i64 nreg, int k, int G, i64 n, const double *__restrict__ av, const double *__restrict__ bv, \
                     const int *__restrict__ netv, const u64 *__restrict__ params, const unsigned *__restrict__ cellw

__device__ __forceinline__ u64 fkey(int net, double a, double b, double f){
  const u64 u = net ? (u64) __double_as_longlong(f) : sw_quot_bits(a, b, f);
  return zero_or_nan(u) ? 0ULL : flip_key(u);
}

// The bucket of the exact key of (a, b, f) in table t, and whether that key is valid (ok; bucket 0 when not), mostly without the
// division. fbucket_fast settles most entries: 0 = no valid key (a or b zero: the quotient is 0 or NaN for any F), 1 = d is the
// exact key's bucket, 2 = not settled (the caller takes fbucket_exact, after its other entries, so a warp's lanes wait for the few
// divisions of its busiest lane instead of one per entry that any lane needs). The network grid's key is F's bits (no division). For
// positive normal a, b, f whose product a b (rounded, as fkey's) stays normal, the quotient from float arithmetic on
// the significands' top 23 fraction bits (three truncations below 2^-23 each, the float product's rounding 2^-24, __fdividef's 2 ulp,
// the double product's rounding 2^-53: relative error rho below 11 2^-24) gives, as the bits of a double (made with integers: no FP64
// conversion), a key within rho 2^53 < 2^32.5 units of the exact key's (2^52 units per binade, counted in the lower one when the two
// straddle a power of 2); when that quotient's exponent leaves the exact quotient normal and the buckets of key - FK_ERR and
// key + FK_ERR (3 2^32) agree, the bucket table being monotone, that is the exact key's bucket. FKEY_FAST=0 settles only the zero and
// network cases.
#ifndef FKEY_FAST
#define FKEY_FAST 1
#endif
#define FK_ERR (3ULL << 32)
__device__ __forceinline__ int fbucket_fast(const LTab &t, int net, double a, double b, double f, unsigned &d){
  const u64 ba = (u64) __double_as_longlong(a), bb = (u64) __double_as_longlong(b), bf = (u64) __double_as_longlong(f);
  if(net){
    if(zero_or_nan(bf)) return 0;
    d = lt_locate(t, flip_key(bf));
    return 1;
  }
  if((ba << 1) == 0 || (bb << 1) == 0) return 0;
#if FKEY_FAST
  const unsigned ea = (unsigned) (ba >> 52), eb = (unsigned) (bb >> 52), ef = (unsigned) (bf >> 52);
  const int ex = (int) ea + (int) eb - 1023;
  if(ea - 1u < 0x7FEu && eb - 1u < 0x7FEu && ef - 1u < 0x7FEu && ex >= 2 && ex <= 2044){
    const float ma = __uint_as_float(0x3F800000u | ((unsigned) (ba >> 29) & 0x7FFFFFu));
    const float mb = __uint_as_float(0x3F800000u | ((unsigned) (bb >> 29) & 0x7FFFFFu));
    const float mf = __uint_as_float(0x3F800000u | ((unsigned) (bf >> 29) & 0x7FFFFFu));
    const unsigned fy = __float_as_uint(__fdividef(__fmul_rn(ma, mb), mf));
    const int eq = (int) (fy >> 23) + 896 + (int) ea + (int) eb - (int) ef - 1023;
    if(eq >= 2 && eq <= 2045){
      const u64 key = flip_key(((u64) eq << 52) | ((u64) (fy & 0x7FFFFFu) << 29));
      const unsigned d0 = lt_locate(t, key - FK_ERR);
      if(d0 == lt_locate(t, key + FK_ERR)){
        d = d0;
        return 1;
      }
    }
  }
#endif
  return 2;
}

__device__ __forceinline__ bool fbucket_exact(const LTab &t, int net, double a, double b, double f, unsigned &d){
  const u64 key = fkey(net, a, b, f);
  if(!key) return false;
  d = lt_locate(t, key);
  return true;
}

extern "C" __global__ void __launch_bounds__(S5_LANES * STR) screen5_count_f(CHUNK_ARGS, SF_GRID_ARGS, unsigned *cnt, u64 *valid){
  MAKE_CHUNK;
  extern __shared__ unsigned hist[];
  __shared__ unsigned nv;
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  for(int q = threadIdx.x; q < S5_SMB / 2; q += blockDim.x) hist[q] = 0;
  if(threadIdx.x == 0) nv = 0;
  __syncthreads();
  const LTab t = ltab(params, cellw, g);
  unsigned *cg = cnt + (i64) g * MM_STRIDE;
  const double *pa = av + g * n + ch.st, *pb = bv + g * n + ch.st;
  const int net = netv[g];
  const i64 end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  unsigned mine = 0;
  for(i64 r = reg0 + (i64) part * S5_LANES + lr; r < end; r += (i64) k * S5_LANES){
    const i64 q0 = ch.r0[r], qc = ch.cc[r], i = q0 + il;
    if(i >= ch.s) continue;
    const double ai = pa[i];
    const double *col = ch.F + (qc - ch.c0) * ch.s + i;
    const int jn = (int) min((i64) STC, ch.c1 - qc);
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl;
      if(i == j) continue;
      unsigned d;
      if(!fbucket_exact(t, net, ai, pb[j], col[(i64) jl * ch.s], d)) continue;
      ++mine;
      if(d < S5_SMB) hist16_add(hist, cg, d);
      else atomicAdd(cg + d, 1u);
    }
  }
  const unsigned w = __reduce_add_sync(0xFFFFFFFFu, mine);
  if((threadIdx.x & 31) == 0 && w) atomicAdd(&nv, w);
  __syncthreads();
  if(threadIdx.x == 0 && nv) atomicAdd(valid + g, (u64) nv);
  for(int q = threadIdx.x; q < S5_SMB / 2; q += blockDim.x){
    const unsigned x = hist[q];
    if(x & 0xFFFFu) atomicAdd(cg + 2 * q, x & 0xFFFFu);
    if(x >> 16) atomicAdd(cg + 2 * q + 1, x >> 16);
  }
}

extern "C" __global__ void __launch_bounds__(S6_LANES * STR) screen6_bounds_f(CHUNK_ARGS, SF_GRID_ARGS, const u64 *__restrict__ sbase,
                                                                              const unsigned *__restrict__ soff, u64 *rows, u64 *col3){
  MAKE_CHUNK;
  __shared__ u64 sd[S6_LANES][3 * STC];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const LTab t = ltab(params, cellw, g);
  const u64 *sb = sbase + (i64) g * (MM_STRIDE / 256 + 1);
  const unsigned *so = soff + (i64) g * (MM_STRIDE + 1);
  const double *pa = av + g * n + ch.st, *pb = bv + g * n + ch.st;
  const int net = netv[g];
  u64 *rg = rows + (i64) g * 3 * n, *cgp = col3 + (i64) g * 3 * n;
  const i64 end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31;
  for(i64 rb = reg0 + (i64) part * S6_LANES; rb < end; rb += (i64) k * S6_LANES){
    const i64 r = rb + lr;
    const bool reg = r < end;
    if(il < 3 * STC) sd[lr][il] = 0;
    __syncthreads();
    i64 q0 = 0, qc = 0, i = 0;
    int jn = 0;
    if(reg){
      q0 = ch.r0[r];
      qc = ch.cc[r];
      i = q0 + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = reg && i < ch.s;
    const double ai = in ? pa[i] : 0.0;
    const double *col = ch.F + (qc - ch.c0) * ch.s + i;
    u64 dl = 0, dh = 0, dc = 0;
    unsigned later = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl;
      u64 l = 0, h = 0;
      unsigned sk = 0;
      if(in){
        unsigned d = 0;
        const int st = i == j ? 0 : fbucket_fast(t, net, ai, pb[j], col[(i64) jl * ch.s], d);
        if(st == 1){
          l = s_at(sb, so, d);
          h = s_at(sb, so, d + 1);
          ++dc;
        } else if(st == 0){
          sk = 1;
        } else {
          later |= 1u << jl;
        }
      }
      dl += l;
      dh += h;
      const u64 wl = redux40(l), wh = redux40(h);
      const unsigned ws = __reduce_add_sync(0xFFFFFFFFu, sk);
      if(lane == 0){
        if(wl) atomicAdd(&sd[lr][3 * jl], wl);
        if(wh) atomicAdd(&sd[lr][3 * jl + 1], wh);
        if(ws) atomicAdd(&sd[lr][3 * jl + 2], (u64) ws);
      }
    }
    while(later){
      const int jl = __ffs(later) - 1;
      later &= later - 1;
      unsigned d;
      if(fbucket_exact(t, net, ai, pb[qc + jl], col[(i64) jl * ch.s], d)){
        const u64 l = s_at(sb, so, d), h = s_at(sb, so, d + 1);
        dl += l;
        dh += h;
        ++dc;
        atomicAdd(&sd[lr][3 * jl], l);
        atomicAdd(&sd[lr][3 * jl + 1], h);
      } else {
        atomicAdd(&sd[lr][3 * jl + 2], 1ULL);
      }
    }
    __syncthreads();
    if(il < 3 * STC){
      const int jl = il / 3, kk = il % 3;
      if(jl < jn && sd[lr][il]) atomicAdd(cgp + 3 * (ch.st + qc + jl) + kk, sd[lr][il]);
    }
    if(in && dc){
      const i64 ci = ch.st + i;
      atomicAdd(rg + ci, dl);
      atomicAdd(rg + n + ci, dh);
      atomicAdd(rg + 2 * n + ci, dc);
    }
    __syncthreads();
  }
}

// The two-level starts of screen6_bounds_l from the 64-bit starts (G rows of MM_STRIDE + 1): sbase = every 256th start, soff = the
// rest as 32-bit offsets; *wide counts offsets of 2^32 or more
extern "C" __global__ void split_starts(const u64 *start, i64 G, u64 *sbase, unsigned *soff, unsigned *wide){
  const i64 t = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  const i64 m = MM_STRIDE + 1, nbase = MM_STRIDE / 256 + 1;
  if(t >= G * m) return;
  const i64 g = t / m, d = t - g * m;
  const u64 b = start[g * m + (d & ~(i64) 255)], o = start[t] - b;
  if((d & 255) == 0) sbase[g * nbase + (d >> 8)] = b;
  if(o >> 32) atomicAdd(wide, 1u);
  soff[t] = (unsigned) o;
}

extern "C" __global__ void __launch_bounds__(S4_THREADS) screen4_bounds_l(CHUNK_ARGS, S4_GRID_ARGS, const ulonglong2 *__restrict__ S2,
                                                                          u64 *rows, u64 *col3){
  MAKE_CHUNK;
  __shared__ u64 sd[S4_LANES][2 * STC], sm[S4_LANES][2 * STC];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const LTab t = ltab(params, cellw, g);
  const ulonglong2 *S = S2 + (i64) g * MM_STRIDE;
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  u64 *rg = rows + (i64) g * 3 * n, *cgp = col3 + (i64) g * 3 * n;
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31;
  for(i64 rb = reg0 + (i64) part * S4_LANES; rb < end; rb += (i64) k * S4_LANES){
    const i64 r = rb + lr;
    const bool reg = r < end;
    if(il < 2 * STC){
      sd[lr][il] = 0;
      sm[lr][il] = 0;
    }
    __syncthreads();
    i64 q0 = 0, qc = 0, i = 0;
    int jn = 0;
    if(reg){
      q0 = ch.r0[r];
      qc = ch.cc[r];
      i = q0 + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = reg && i < ch.s;
    const i64 I = i >> 3, c1i = in ? p1[i] : 0, c2i = in ? p2[i] : 0;
    u64 dl = 0, dh = 0, ml = 0, mh = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      u64 l = 0, h = 0, lm = 0, hm = 0;
      if(in && I <= J && i != j){
        const i64 x = sg * lam_at(ch, S0, i, j);
        const ulonglong2 b = S[lt_locate(t, ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN)];
        l = b.x;
        h = b.y;
        if(I < J){
          const ulonglong2 e = S[lt_locate(t, ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN)];
          lm = e.x;
          hm = e.y;
        }
      }
      dl += l;
      dh += h;
      ml += lm;
      mh += hm;
      const u64 wl = redux40(l), wh = redux40(h), xl = redux40(lm), xh = redux40(hm);
      if(lane == 0){
        if(wl) atomicAdd(&sd[lr][2 * jl], wl);
        if(wh) atomicAdd(&sd[lr][2 * jl + 1], wh);
        if(xl) atomicAdd(&sm[lr][2 * jl], xl);
        if(xh) atomicAdd(&sm[lr][2 * jl + 1], xh);
      }
    }
    __syncthreads();
    if(il < 2 * STC){
      const int jl = il >> 1, kk = il & 1;
      if(jl < jn){
        const i64 j = ch.st + qc + jl;
        if(sd[lr][il]) atomicAdd(cgp + 3 * j + kk, sd[lr][il]);
        if(sm[lr][il]) atomicAdd(rg + (i64) kk * n + j, sm[lr][il]);
      }
    }
    if(in){
      const i64 ci = ch.st + i;
      if(dl) atomicAdd(rg + ci, dl);
      if(dh) atomicAdd(rg + n + ci, dh);
      if(ml) atomicAdd(cgp + 3 * ci, ml);
      if(mh) atomicAdd(cgp + 3 * ci + 1, mh);
    }
    __syncthreads();
  }
}

// The bucket bounds of each grid as pairs from the 32-bit counts: S2[g][d] = (start[d], start[d + 1]), start = the exclusive scan (64-bit)
extern "C" __global__ void pair_starts(const u64 *start, i64 G, u64 *S2){
  const i64 t = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= G * MM_STRIDE) return;
  const i64 g = t / MM_STRIDE, d = t - g * MM_STRIDE;
  S2[2 * t] = start[g * (MM_STRIDE + 1) + d];
  S2[2 * t + 1] = start[g * (MM_STRIDE + 1) + d + 1];
}

extern "C" __global__ void __launch_bounds__(STR) sweep_bounds_l(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, const u64 *start, u64 *rows,
                                                                 u64 *col3){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  bounds_body<true>(ch, q, t, start, rows, col3);
}

extern "C" __global__ void __launch_bounds__(STR) sweep_bounds_f(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, const u64 *start, u64 *rows,
                                                                 u64 *col3){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  bounds_body<false>(ch, q, t, start, rows, col3);
}

// Ranking by key-range passes: the keys of grid g in buckets [d0[g], d1[g]) (an empty range skips the grid) appended to the grid's
// pool segment at off[g] + cursor[g], with the entry's cell pair (row << 32 | column, layout cells). A CTA counts its keys first and
// takes its places with one atomic per grid.
template <bool LAM>
__device__ void emit_body(const Chunk &ch, const Grids &q, const Tables &t, const i64 *d0, const i64 *d1, const u64 *off, u64 *cursor,
                          u64 *pkeys, u64 *ppos){
  extern __shared__ i64 v[];
  __shared__ u64 wsum[STR / 32], base;
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for(int g = 0; g < q.G; ++g){
    const i64 a = d0[g], b = d1[g];
    if(a >= b) continue;
    u64 mine = 0;
    for(int jl = 0; jl < STC; ++jl){
      u64 kd, km;
      entry_keys<LAM>(ch, q, g, i, cc + jl, v[jl * STR + il], kd, km);
      if(kd){
        const i64 d = sw_locate(t, g, kd);
        mine += d >= a && d < b;
      }
      if(km){
        const i64 d = sw_locate(t, g, km);
        mine += d >= a && d < b;
      }
    }
    u64 x = mine;
    for(int o = 1; o < 32; o <<= 1){
      const u64 y = __shfl_up_sync(0xFFFFFFFFu, x, o);
      if(lane >= (unsigned) o) x += y;
    }
    if(lane == 31) wsum[warp] = x;
    __syncthreads();
    if(threadIdx.x == 0){
      u64 tot = 0;
      for(int w = 0; w < STR / 32; ++w){
        const u64 c = wsum[w];
        wsum[w] = tot;
        tot += c;
      }
      base = tot ? off[g] + atomicAdd(cursor + g, tot) : 0;
    }
    __syncthreads();
    u64 p = base + wsum[warp] + x - mine;
    if(mine){
      for(int jl = 0; jl < STC; ++jl){
        const i64 j = cc + jl;
        u64 kd, km;
        entry_keys<LAM>(ch, q, g, i, j, v[jl * STR + il], kd, km);
        if(kd){
          const i64 d = sw_locate(t, g, kd);
          if(d >= a && d < b){
            pkeys[p] = kd;
            ppos[p] = ((u64) (ch.st + i) << 32) | (u64) (ch.st + j);
            ++p;
          }
        }
        if(km){
          const i64 d = sw_locate(t, g, km);
          if(d >= a && d < b){
            pkeys[p] = km;
            ppos[p] = ((u64) (ch.st + j) << 32) | (u64) (ch.st + i);
            ++p;
          }
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(STR) sweep_emit_l(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, const i64 *d0, const i64 *d1,
                                                               const u64 *off, u64 *cursor, u64 *pkeys, u64 *ppos){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  emit_body<true>(ch, q, t, d0, d1, off, cursor, pkeys, ppos);
}

extern "C" __global__ void __launch_bounds__(STR) sweep_emit_f(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, const i64 *d0, const i64 *d1,
                                                               const u64 *off, u64 *cursor, u64 *pkeys, u64 *ppos){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  emit_body<false>(ch, q, t, d0, d1, off, cursor, pkeys, ppos);
}

// Ranking passes without positions (one grid, G = 1). A pass takes R's buckets [d0, d1); bucket d is cut into 2^fk[d - d0] fine
// buckets by the key bits below its own width (2^shift keys: bucket_of's sub-bucket), numbered from fstart[d - d0]; the catch-alls (0,
// nb + 1) stay whole. Pass steps: fine_count (keys per fine bucket), place (each key into its fine bucket's slots from fpos, the scan
// of the counts), fine_sort (each fine bucket sorted), and rank: each key made again, its place in its sorted fine bucket found by
// binary search, its min rank - 1 = below (the valid keys of the buckets under d0) + that place, added to its row and column. The
// rank sweep also counts the next pass's fine buckets.
struct Pass {
  i64 d0, d1;
  const unsigned *fstart;
  const unsigned char *fk;
};

__device__ __forceinline__ i64 sw_fine(const Tables &t, const Pass &p, u64 key){
  const u64 *pr = t.params, *cb = t.cell_base, *cs = t.cell_shift;
  const u64 lo = pr[0], mask = pr[2], ncoarse = pr[3], nb = pr[4];
  const int cshift = (int) pr[1];
  i64 d;
  u64 within = 0;
  int sh = 0;
  if(key < lo){
    d = 0;
  } else {
    const u64 x = key - lo, c = x >> cshift;
    if(c >= ncoarse){
      d = (i64) nb + 1;
    } else {
      sh = (int) cs[c];
      const u64 xm = x & mask;
      d = (i64) (cb[c] + (xm >> sh));
      within = sh ? (xm & (((u64) 1 << sh) - 1)) : 0;
    }
  }
  if(d < p.d0 || d >= p.d1) return -1;
  const int k = p.fk[d - p.d0];
  return (i64) p.fstart[d - p.d0] + (k ? (i64) (within >> (sh - k)) : 0);
}

#define PASS_ARGS i64 pd0, i64 pd1, const unsigned *pfstart, const unsigned char *pfk
#define MAKE_PASS Pass ps{pd0, pd1, pfstart, pfk}

// The fine buckets of a pass counted (fcnt), or with place the keys put in them (fcur: each fine bucket's next slot, from fpos)
template <bool LAM>
__device__ void fine_body(const Chunk &ch, const Grids &q, const Tables &t, const Pass &ps, int place, unsigned *fcnt, u64 *fcur,
                          u64 *pool){
  extern __shared__ i64 v[];
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  for(int jl = 0; jl < STC; ++jl){
    u64 kd, km;
    entry_keys<LAM>(ch, q, 0, i, cc + jl, v[jl * STR + il], kd, km);
    if(kd){
      const i64 f = sw_fine(t, ps, kd);
      if(f >= 0){
        if(place) pool[atomicAdd(fcur + f, 1ULL)] = kd;
        else atomicAdd(fcnt + f, 1u);
      }
    }
    if(km){
      const i64 f = sw_fine(t, ps, km);
      if(f >= 0){
        if(place) pool[atomicAdd(fcur + f, 1ULL)] = km;
        else atomicAdd(fcnt + f, 1u);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(STR) fine_count_l(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, PASS_ARGS, int place, unsigned *fcnt,
                                                               u64 *fcur, u64 *pool){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  MAKE_PASS;
  fine_body<true>(ch, q, t, ps, place, fcnt, fcur, pool);
}

extern "C" __global__ void __launch_bounds__(STR) fine_count_f(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, PASS_ARGS, int place, unsigned *fcnt,
                                                               u64 *fcur, u64 *pool){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  MAKE_PASS;
  fine_body<false>(ch, q, t, ps, place, fcnt, fcur, pool);
}

// The place of key k in its fine bucket's sorted keys pool[a, b): the keys below it
__device__ __forceinline__ u64 fine_rank(const u64 *pool, u64 a, u64 b, u64 k){
  u64 lo = a, hi = b;
  while(lo < hi){
    const u64 m = (lo + hi) >> 1;
    if(pool[m] < k) lo = m + 1;
    else hi = m;
  }
  return lo;
}

// The rank sweep of a pass (rank set): each key's min rank - 1 (below + its place in the pool) added per row and column as
// bounds_body adds bounds; with count set, the next pass's fine buckets counted (nfcnt)
template <bool LAM>
__device__ void rank_body(const Chunk &ch, const Grids &q, const Tables &t, int rank, const Pass &ps, const u64 *fpos, u64 below,
                          const u64 *pool, u64 *rsum, u64 *csum, int count, const Pass &nx, unsigned *nfcnt){
  extern __shared__ i64 v[];
  __shared__ u64 sd[STC], sm[STC];
  const i64 r0 = ch.r0[blockIdx.x], cc = ch.cc[blockIdx.x];
  load_region<LAM>(ch, r0, cc, v);
  if(threadIdx.x < STC){
    sd[threadIdx.x] = 0;
    sm[threadIdx.x] = 0;
  }
  __syncthreads();
  const i64 il = threadIdx.x, i = r0 + il;
  const unsigned lane = threadIdx.x & 31;
  u64 rd = 0, cm = 0;
  for(int jl = 0; jl < STC; ++jl){
    u64 kd, km, xd = 0, xm = 0;
    entry_keys<LAM>(ch, q, 0, i, cc + jl, v[jl * STR + il], kd, km);
    if(kd){
      if(rank){
        const i64 f = sw_fine(t, ps, kd);
        if(f >= 0) xd = below + fine_rank(pool, fpos[f], fpos[f + 1], kd);
      }
      if(count){
        const i64 f = sw_fine(t, nx, kd);
        if(f >= 0) atomicAdd(nfcnt + f, 1u);
      }
    }
    if(km){
      if(rank){
        const i64 f = sw_fine(t, ps, km);
        if(f >= 0) xm = below + fine_rank(pool, fpos[f], fpos[f + 1], km);
      }
      if(count){
        const i64 f = sw_fine(t, nx, km);
        if(f >= 0) atomicAdd(nfcnt + f, 1u);
      }
    }
    if(rank){
      rd += xd;
      cm += xm;
      const u64 wd = sw_warp_sum(xd), wm = sw_warp_sum(xm);
      if(lane == 0){
        if(wd) atomicAdd(sd + jl, wd);
        if(wm) atomicAdd(sm + jl, wm);
      }
    }
  }
  if(!rank) return;
  __syncthreads();
  if(threadIdx.x < STC && cc + threadIdx.x < ch.c1){
    const i64 j = ch.st + cc + threadIdx.x;
    if(sd[threadIdx.x]) atomicAdd(csum + j, sd[threadIdx.x]);
    if(sm[threadIdx.x]) atomicAdd(rsum + j, sm[threadIdx.x]);
  }
  if(i < ch.s){
    if(rd) atomicAdd(rsum + ch.st + i, rd);
    if(cm) atomicAdd(csum + ch.st + i, cm);
  }
}

#define NEXT_ARGS i64 nd0, i64 nd1, const unsigned *nfstart, const unsigned char *nfk
#define MAKE_NEXT Pass nx{nd0, nd1, nfstart, nfk}

extern "C" __global__ void __launch_bounds__(STR) fine_rank_l(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, int rank, PASS_ARGS, const u64 *fpos,
                                                              u64 below, const u64 *pool, u64 *rsum, u64 *csum, int count, NEXT_ARGS,
                                                              unsigned *nfcnt){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  MAKE_PASS;
  MAKE_NEXT;
  rank_body<true>(ch, q, t, rank, ps, fpos, below, pool, rsum, csum, count, nx, nfcnt);
}

extern "C" __global__ void __launch_bounds__(STR) fine_rank_f(CHUNK_ARGS, GRID_ARGS, TABLE_ARGS, int rank, PASS_ARGS, const u64 *fpos,
                                                              u64 below, const u64 *pool, u64 *rsum, u64 *csum, int count, NEXT_ARGS,
                                                              unsigned *nfcnt){
  MAKE_CHUNK;
  MAKE_GRIDS;
  MAKE_TABLES;
  MAKE_PASS;
  MAKE_NEXT;
  rank_body<false>(ch, q, t, rank, ps, fpos, below, pool, rsum, csum, count, nx, nfcnt);
}

// Batched ranking passes in memory mode, one grid per CTA over slices (as screen5 / screen6): every grid of the batch takes its next
// run of buckets [d0[g], d1[g]) in the same pass (an empty run skips the grid); bucket d's fine buckets are numbered from fbase[g] +
// fstart[foff[g] + d - d0[g]] (fk[...] bits), all grids' fine buckets in one row, all grids' keys in one pool (fpos: the scan of the
// fine counts, so grid g's keys start at pbase[g]). Count, place and rank as fine_body / rank_body; rows and columns as screen6.
struct FPass {
  const i64 *d0, *d1;
  const u64 *foff, *fbase;
  const unsigned *fstart;
  const unsigned char *fk;
};

#define FPASS_ARGS const i64 *pd0, const i64 *pd1, const u64 *pfoff, const u64 *pfbase, const unsigned *pfstart, const unsigned char *pfk
#define MAKE_FPASS FPass fp{pd0, pd1, pfoff, pfbase, pfstart, pfk}
#define FNEXT_ARGS const i64 *nd0, const i64 *nd1, const u64 *nfoff, const u64 *nfbase, const unsigned *nfstart, const unsigned char *nfk
#define MAKE_FNEXT FPass fn{nd0, nd1, nfoff, nfbase, nfstart, nfk}

// The fine bucket of a key in grid g's run of p, -1 outside it
__device__ __forceinline__ i64 fp_fine(const LTab &t, const FPass &p, i64 a, i64 b, u64 foff, u64 fbase, u64 key){
  i64 d;
  u64 within = 0;
  int sh = 0;
  if(key < t.lo){
    d = 0;
  } else {
    const u64 x = key - t.lo, c = x >> t.cshift;
    if(c >= t.ncoarse){
      d = (i64) t.nb + 1;
    } else {
      const unsigned w = __ldg(t.cw + c);
      sh = (int) (w >> 16);
      const u64 xm = x & t.mask;
      d = (i64) ((w & 0xFFFFu) + (xm >> sh));
      within = sh ? (xm & (((u64) 1 << sh) - 1)) : 0;
    }
  }
  if(d < a || d >= b) return -1;
  const u64 idx = foff + (u64) (d - a);
  const int kk = p.fk[idx];
  return (i64) (fbase + p.fstart[idx] + (kk ? (within >> (sh - kk)) : 0));
}

extern "C" __global__ void __launch_bounds__(S5_LANES * STR) fine3_count_l(CHUNK_ARGS, S4_GRID_ARGS, FPASS_ARGS, int place,
                                                                           unsigned *fcnt, u64 *fcur, u64 *pool){
  MAKE_CHUNK;
  MAKE_FPASS;
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const i64 a = fp.d0[g], b = fp.d1[g];
  if(a >= b) return;
  const u64 foff = fp.foff[g], fbase = fp.fbase[g];
  const LTab t = ltab(params, cellw, g);
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  for(i64 r = reg0 + (i64) part * S5_LANES + lr; r < end; r += (i64) k * S5_LANES){
    const i64 q0 = ch.r0[r], qc = ch.cc[r], i = q0 + il;
    if(i >= ch.s) continue;
    const i64 I = i >> 3, c1i = p1[i], c2i = p2[i];
    const int jn = (int) min((i64) STC, ch.c1 - qc);
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      if(I > J || i == j) continue;
      const i64 x = sg * lam_at(ch, S0, i, j);
      const u64 kd = ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN;
      const i64 f = fp_fine(t, fp, a, b, foff, fbase, kd);
      if(f >= 0){
        if(place) pool[atomicAdd(fcur + f, 1ULL)] = kd;
        else atomicAdd(fcnt + f, 1u);
      }
      if(I < J){
        const u64 km = ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN;
        const i64 e = fp_fine(t, fp, a, b, foff, fbase, km);
        if(e >= 0){
          if(place) pool[atomicAdd(fcur + e, 1ULL)] = km;
          else atomicAdd(fcnt + e, 1u);
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(S5_LANES * STR) fine3_rank_l(CHUNK_ARGS, S4_GRID_ARGS, FPASS_ARGS, const u64 *fpos,
                                                                          const u64 *below, const u64 *pbase, const u64 *pool, u64 *rsum,
                                                                          u64 *csum, int count, FNEXT_ARGS, unsigned *nfcnt){
  MAKE_CHUNK;
  MAKE_FPASS;
  MAKE_FNEXT;
  __shared__ u64 sd[S5_LANES][STC], sm[S5_LANES][STC];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const i64 a = fp.d0[g], b = fp.d1[g], na = count ? fn.d0[g] : 0, nb_ = count ? fn.d1[g] : 0;
  const bool rk = a < b, ct = na < nb_;
  if(!rk && !ct) return;
  const u64 foff = fp.foff[g], fbase = fp.fbase[g], xfoff = count ? fn.foff[g] : 0, xfbase = count ? fn.fbase[g] : 0;
  const u64 bel = rk ? below[g] - pbase[g] : 0;
  const LTab t = ltab(params, cellw, g);
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  u64 *rs = rsum + (i64) g * n + ch.st, *cs = csum + (i64) g * n + ch.st;
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31;
  for(i64 rb = reg0 + (i64) part * S5_LANES; rb < end; rb += (i64) k * S5_LANES){
    const i64 r = rb + lr;
    const bool reg = r < end;
    if(il < STC){
      sd[lr][il] = 0;
      sm[lr][il] = 0;
    }
    __syncthreads();
    i64 qc = 0, i = 0;
    int jn = 0;
    if(reg){
      qc = ch.cc[r];
      i = ch.r0[r] + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = reg && i < ch.s;
    const i64 I = i >> 3, c1i = in ? p1[i] : 0, c2i = in ? p2[i] : 0;
    u64 rd = 0, cm = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      u64 xd = 0, xm = 0;
      if(in && I <= J && i != j){
        const i64 x = sg * lam_at(ch, S0, i, j);
        const u64 kd = ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN;
        if(rk){
          const i64 f = fp_fine(t, fp, a, b, foff, fbase, kd);
          if(f >= 0) xd = bel + fine_rank(pool, fpos[f], fpos[f + 1], kd);
        }
        if(ct){
          const i64 f = fp_fine(t, fn, na, nb_, xfoff, xfbase, kd);
          if(f >= 0) atomicAdd(nfcnt + f, 1u);
        }
        if(I < J){
          const u64 km = ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN;
          if(rk){
            const i64 f = fp_fine(t, fp, a, b, foff, fbase, km);
            if(f >= 0) xm = bel + fine_rank(pool, fpos[f], fpos[f + 1], km);
          }
          if(ct){
            const i64 f = fp_fine(t, fn, na, nb_, xfoff, xfbase, km);
            if(f >= 0) atomicAdd(nfcnt + f, 1u);
          }
        }
      }
      rd += xd;
      cm += xm;
      const u64 wd = redux40(xd), wm = redux40(xm);
      if(lane == 0){
        if(wd) atomicAdd(&sd[lr][jl], wd);
        if(wm) atomicAdd(&sm[lr][jl], wm);
      }
    }
    __syncthreads();
    if(il < STC && il < jn){
      if(sd[lr][il]) atomicAdd(cs + qc + il, sd[lr][il]);
      if(sm[lr][il]) atomicAdd(rs + qc + il, sm[lr][il]);
    }
    if(in){
      if(rd) atomicAdd(rs + i, rd);
      if(cm) atomicAdd(cs + i, cm);
    }
    __syncthreads();
  }
}

// Fine buckets sorted in place: a warp per bucket of up to 32 keys (bitonic in registers, padded with the largest key); a CTA of 256
// per bucket of up to FSORT_CTA keys (bitonic in shared memory); larger buckets are listed (big) for a sort on the host side
#define FSORT_CTA 2048
extern "C" __global__ void fine_sort_small(const u64 *fpos, i64 nf, u64 *pool, unsigned *mid, unsigned *nmid, unsigned *big,
                                           unsigned *nbig){
  const i64 w = ((i64) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const unsigned lane = threadIdx.x & 31;
  if(w >= nf) return;
  const u64 a = fpos[w], n = fpos[w + 1] - a;
  if(n < 2) return;
  if(n > 32){
    if(lane == 0){
      if(n <= FSORT_CTA) mid[atomicAdd(nmid, 1u)] = (unsigned) w;
      else big[atomicAdd(nbig, 1u)] = (unsigned) w;
    }
    return;
  }
  u64 x = lane < n ? pool[a + lane] : ~0ULL;
  for(int k = 2; k <= 32; k <<= 1){
    for(int j = k >> 1; j > 0; j >>= 1){
      const u64 y = __shfl_xor_sync(0xFFFFFFFFu, x, j);
      const bool up = (lane & k) == 0, low = (lane & j) == 0;
      x = (low == up) ? (x < y ? x : y) : (x < y ? y : x);
    }
  }
  if(lane < n) pool[a + lane] = x;
}

extern "C" __global__ void __launch_bounds__(256) fine_sort_mid(const u64 *fpos, const unsigned *mid, u64 *pool){
  __shared__ u64 s[FSORT_CTA];
  const unsigned w = mid[blockIdx.x];
  const u64 a = fpos[w], n = fpos[w + 1] - a;
  unsigned m = 64;
  while(m < n) m <<= 1;
  for(unsigned q = threadIdx.x; q < m; q += blockDim.x) s[q] = q < n ? pool[a + q] : ~0ULL;
  __syncthreads();
  for(unsigned k = 2; k <= m; k <<= 1){
    for(unsigned j = k >> 1; j > 0; j >>= 1){
      for(unsigned q = threadIdx.x; q < m; q += blockDim.x){
        const unsigned p = q ^ j;
        if(p > q){
          const bool up = (q & k) == 0;
          const u64 x = s[q], y = s[p];
          if((x > y) == up){
            s[q] = y;
            s[p] = x;
          }
        }
      }
      __syncthreads();
    }
  }
  for(unsigned q = threadIdx.x; q < n; q += blockDim.x) pool[a + q] = s[q];
}

// A sorted pool segment's min ranks - 1 (rbase, the valid keys below the pass's buckets, plus the first place of the key's run) added
// to each entry's row and column sums (idx: the sort's permutation into the cell pairs ppos)
extern "C" __global__ void pool_sums(const u64 *sorted, const u64 *idx, const u64 *ppos, i64 m, u64 rbase, u64 *row_sum, u64 *col_sum){
  const i64 v = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(v >= m) return;
  const u64 k = sorted[v];
  i64 lo = v;
  if(v > 0 && sorted[v - 1] == k){
    lo = 0;
    i64 hi = v;
    while(lo < hi){
      const i64 mid = (lo + hi) >> 1;
      if(sorted[mid] < k) lo = mid + 1;
      else hi = mid;
    }
  }
  const u64 p = ppos[idx[v]], rank = rbase + (u64) lo;
  atomicAdd(row_sum + (p >> 32), rank);
  atomicAdd(col_sum + (p & 0xFFFFFFFFULL), rank);
}

// R's key sample of each grid from the sampled entries' values (sval: Lambda in full, or F's bits) and cells (si, sj: layout cells;
// diagonal entries give 0): skeys[g * ns + k]
extern "C" __global__ void sample_keys_l(GRID_ARGS, const i64 *sval, const i64 *si, const i64 *sj, i64 ns, u64 *skeys){
  MAKE_GRIDS;
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= ns) return;
  for(int g = 0; g < q.G; ++g) skeys[(i64) g * ns + k] = si[k] == sj[k] ? 0ULL : key_l(q, g, si[k], sj[k], sval[k]);
}

extern "C" __global__ void sample_keys_f(GRID_ARGS, const i64 *sval, const i64 *si, const i64 *sj, i64 ns, u64 *skeys){
  MAKE_GRIDS;
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= ns) return;
  for(int g = 0; g < q.G; ++g){
    skeys[(i64) g * ns + k] = si[k] == sj[k] ? 0ULL : key_f(q, g, si[k], sj[k], __longlong_as_double(sval[k]));
  }
}

// Memory mode's per-cell key parts on the GPU (f2.grid_keys without the block base): c1 = round_shift(fixlog52(a), sh), c2 =
// round_shift(fixlog52(b) - lD52, sh); the network grid c1 = 0, c2 = kD
__device__ __forceinline__ i64 sw_round_shift(i64 v, int sh){
  return sh > 0 ? (v + ((i64) 1 << (sh - 1))) >> sh : v;
}

extern "C" __global__ void key_parts(const double *a, const double *b, const i64 *lD52, const i64 *kD, int net, i64 n, int sh, i64 *c1,
                                     i64 *c2){
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= n) return;
  if(net){
    c1[k] = 0;
    c2[k] = kD[k];
    return;
  }
  c1[k] = sw_round_shift(hc::fixlog52_bits((u64) __double_as_longlong(a[k])), sh);
  c2[k] = sw_round_shift(hc::fixlog52_bits((u64) __double_as_longlong(b[k])) - lD52[k], sh);
}

// Lambda of one chunk made from the factors, the arithmetic of grid.cuh's lambda_pass (influence.h's influence_lambda): pass 0 (rows
// i, lanes j of the chunk) keeps fixlog52(F(i, j) / D_j) at the entry's slot, pass 1 (rows j of the chunk, lanes i <= (j | 7)) adds
// fixlog52(F(j, i) / D_i) and keeps Lambda and the chunk's least and largest. Slots are numbered from the chunk's first (tile column
// J0); CTA b works on row b / nlb, lanes 256 (b % nlb) + threadIdx.x from the first lane.
__device__ __forceinline__ u64 sw_div_bits(double x, double y){
  const u64 bx = (u64) __double_as_longlong(x), by = (u64) __double_as_longlong(y);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(by) && hc::div_bits(bx, by, &q)) return q;
  return (u64) __double_as_longlong(__ddiv_rn(x, y));
}

extern "C" __global__ void __launch_bounds__(256) lambda_chunk(int pass, const int *cell, i64 s, i64 J0, i64 J1, i64 nlb, const i64 *nptr,
                                                              const int *nedge, const double *ny, const double *Zen, i64 N, const double *Dn,
                                                              double rc, int sh, i64 *lam, i64 *mm, unsigned *bad){
  const i64 jlo = 8 * J0, jhi = min(8 * J1, s);
  const i64 b = blockIdx.x, row = (pass == 0 ? 0 : jlo) + b / nlb, other = 256 * (b % nlb) + threadIdx.x + (pass == 0 ? jlo : 0);
  i64 lo_other, hi_other;
  if(pass == 0){
    if(row >= jhi) return;
    lo_other = max(jlo, row & ~(i64) 7);
    hi_other = jhi - 1;
  } else {
    if(row >= jhi) return;
    lo_other = 0;
    hi_other = min(s - 1, row | 7);
  }
  const i64 first = 256 * (b % nlb) + (pass == 0 ? jlo : 0);
  if(first > hi_other || first + 255 < lo_other) return;
  const bool want = other >= lo_other && other <= hi_other && other != row;
  const int mr = cell[row], mo = want ? cell[other] : cell[row];
  double acc = 0.0;
  for(i64 k = nptr[mr]; k < nptr[mr + 1]; ++k){
    const double z = Zen[(i64) nedge[k] * N + mo];
    acc = __dadd_rn(acc, __dmul_rn(ny[k], z));
  }
  if(!want) return;
  const double Fv = __dmul_rn(rc, acc);
  const double f = __longlong_as_double((long long) sw_div_bits(Fv, Dn[other]));
  if(!(f > 0) || !(f < 1.0 / 0.0)){
    atomicAdd(bad, 1u);
    return;
  }
  const i64 fl = hc::fixlog52_bits((u64) __double_as_longlong(f));
  const i64 i = pass == 0 ? row : other, j = pass == 0 ? other : row;
  const i64 slot = (i64) (hc::tile_offset48(i, j) / 6) - 64 * (J0 * (J0 + 1) / 2);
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

// A chunk's slots as 6-byte offsets from its base (uint16 words; unset slots, the diagonal and past the block, stay 0); *wide counts
// offsets outside [0, 2^48)
#define LAM_UNSET ((i64) 0x8000000000000000LL)
extern "C" __global__ void lambda_chunk_write(const i64 *lam, i64 n6, i64 base, unsigned short *words, unsigned *wide){
  const i64 k = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(k >= n6) return;
  const i64 l = lam[k];
  unsigned short *w = words + 3 * k;
  if(l == LAM_UNSET){
    w[0] = 0;
    w[1] = 0;
    w[2] = 0;
    return;
  }
  const i64 d = l - base;
  if(d < 0 || (d >> 48)) atomicAdd(wide, 1u);
  w[0] = (unsigned short) d;
  w[1] = (unsigned short) (d >> 16);
  w[2] = (unsigned short) (d >> 32);
}

// Columns [c0, c0 + w) of a within-sample block of F, grid.cuh's fill_blocks entry for entry, column-major from column c0
extern "C" __global__ void __launch_bounds__(256) fill_panel(const int *cell, i64 s, i64 c0, i64 w, const i64 *nptr, const int *nedge,
                                                             const double *ny, const double *Zen, i64 N, const double *rs,
                                                             const double *delta, double r, double rc, double *out){
  __shared__ double tile[32][33];
  const i64 i0 = (i64) blockIdx.y * 32, j0 = c0 + (i64) blockIdx.x * 32, cend = c0 + w;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const i64 j = j0 + lane;
  const int mj = j < cend ? cell[j] : 0;
  for(int q = 0; q < 4; ++q){
    const i64 i = i0 + warp * 4 + q;
    double f = 0.0;
    if(i < s && j < cend){
      const int mi = cell[i];
      double acc = 0.0;
      for(i64 k = nptr[mi]; k < nptr[mi + 1]; ++k) acc = __dadd_rn(acc, __dmul_rn(ny[k], Zen[(i64) nedge[k] * N + mj]));
      f = __dmul_rn(rc, acc);
      if(mi == mj) f = __dadd_rn(f, __longlong_as_double((long long) sw_div_bits(__dmul_rn(r, rs[mj]), delta[mj])));
    }
    tile[warp * 4 + q][lane] = f;
  }
  __syncthreads();
  for(int q = 0; q < 4; ++q){
    const int jl = warp * 4 + q;
    const i64 jj = j0 + jl, ii = i0 + lane;
    if(jj < cend && ii < s) out[(jj - c0) * s + ii] = tile[lane][jl];
  }
}

// Ranking passes by bucket ranking (the 64 GB path): a pass's keys and cell pairs are emitted into a pool (sweep_emit), counted per
// fine bucket of the pass (sw_fine, about FINE keys each), written into their fine buckets in two partition passes (super-bucket =
// fine bucket >> 8, then the low 8 bits; Zagha and Blelloch's partitioned scatter as grid.cuh's, with 64-bit cell pairs), and each
// fine bucket ranked in one CTA (rank.cuh's rank_pairs0 / 1).
#define SPT 256
#define SPCOLS 8
#define SPCAP (SPT * SPCOLS)

extern "C" __global__ void pool_fcount(const u64 *keys, i64 m, TABLE_ARGS, PASS_ARGS, unsigned *fcnt, unsigned *bad){
  MAKE_TABLES;
  MAKE_PASS;
  const i64 v = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if(v >= m) return;
  const i64 f = sw_fine(t, ps, keys[v]);
  if(f < 0) atomicAdd(bad, 1u);
  else atomicAdd(fcnt + f, 1u);
}

__device__ __forceinline__ unsigned sw_scan256(unsigned v, unsigned *wsum, unsigned *tot){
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

struct PartSmem64 {
  unsigned hist[256], lbase[256], gbase[256], wsum[8], tot;
  u64 key[SPCAP];
  u64 pos[SPCAP];
  unsigned char dig[SPCAP];
};

// Partition SPCAP entries per CTA by the 8-bit digit (f >> shift) & 255 of their fine bucket f: from the whole pool in tiles (fine 0),
// or from the chunks of the buckets one level up (fine 1: chunk table as grid.cuh's make_chunks, cursor + 256 x bucket) into runs
extern "C" __global__ void __launch_bounds__(SPT) pool_scatter(int fine, int shift, const u64 *ikeys, const u64 *ipos, i64 m, const unsigned *chunks,
                                                              const unsigned *nchunks, TABLE_ARGS, PASS_ARGS, unsigned *cursor, u64 *okeys,
                                                              u64 *opos){
  MAKE_TABLES;
  MAKE_PASS;
  extern __shared__ __align__(16) char smraw[];
  PartSmem64 &sm = *reinterpret_cast<PartSmem64 *>(smraw);
  i64 e0, cnt;
  unsigned *cur = cursor;
  if(fine){
    if(blockIdx.x >= *nchunks) return;
    const unsigned sup = chunks[3 * blockIdx.x];
    e0 = chunks[3 * blockIdx.x + 1];
    cnt = chunks[3 * blockIdx.x + 2];
    cur = cursor + 256 * (i64) sup;
  } else {
    e0 = (i64) blockIdx.x * SPCAP;
    cnt = min((i64) SPCAP, m - e0);
  }
  u64 k[SPCOLS], p[SPCOLS];
  int g[SPCOLS];
  unsigned lr[SPCOLS];
  sm.hist[threadIdx.x] = 0;
  __syncthreads();
#pragma unroll
  for(int i = 0; i < SPCOLS; ++i){
    const i64 q = (i64) i * SPT + threadIdx.x;
    g[i] = -1;
    k[i] = 0;
    p[i] = 0;
    if(q < cnt){
      k[i] = ikeys[e0 + q];
      p[i] = ipos[e0 + q];
      const i64 f = sw_fine(t, ps, k[i]);
      g[i] = (int) ((f >> shift) & 255);
    }
    lr[i] = g[i] >= 0 ? atomicAdd(sm.hist + g[i], 1u) : 0u;
  }
  __syncthreads();
  const unsigned h = sm.hist[threadIdx.x];
  sm.lbase[threadIdx.x] = sw_scan256(h, sm.wsum, &sm.tot);
  sm.gbase[threadIdx.x] = h ? atomicAdd(cur + threadIdx.x, h) : 0u;
  __syncthreads();
#pragma unroll
  for(int i = 0; i < SPCOLS; ++i){
    if(g[i] < 0) continue;
    const unsigned q = sm.lbase[g[i]] + lr[i];
    sm.key[q] = k[i];
    sm.pos[q] = p[i];
    sm.dig[q] = (unsigned char) g[i];
  }
  __syncthreads();
  const unsigned tot = sm.tot;
  for(unsigned q = threadIdx.x; q < tot; q += SPT){
    const unsigned dg = sm.dig[q], o = sm.gbase[dg] + (q - sm.lbase[dg]);
    okeys[o] = sm.key[q];
    opos[o] = sm.pos[q];
  }
}

extern "C" __global__ void pool_smem_bytes(unsigned *out){
  out[0] = sizeof(PartSmem64);
}

// One grid's keys in R's buckets [a, b) with their cell pairs appended to the pool (memory mode, k CTAs over slices as screen5): each
// lane counts its region's keys, the CTA takes its places with one atomic per group of regions, then writes them
extern "C" __global__ void __launch_bounds__(S5_LANES * STR) brank_emit_l(CHUNK_ARGS, S4_GRID_ARGS, i64 a, i64 b, u64 *cursor, u64 *pkeys,
                                                                          u64 *ppos){
  MAKE_CHUNK;
  __shared__ u64 wsum[S5_LANES * STR / 32], base;
  const int part = blockIdx.x % k;
  const LTab t = ltab(params, cellw, 0);
  const i64 *p1 = c1v + ch.st, *p2 = c2v + ch.st, sg = sgnv[0];
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for(i64 rb = reg0 + (i64) part * S5_LANES; rb < end; rb += (i64) k * S5_LANES){
    const i64 r = rb + lr;
    i64 qc = 0, i = 0;
    int jn = 0;
    if(r < end){
      qc = ch.cc[r];
      i = ch.r0[r] + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = r < end && i < ch.s;
    const i64 I = i >> 3, c1i = in ? p1[i] : 0, c2i = in ? p2[i] : 0;
    u64 mine = 0;
    if(in){
      for(int jl = 0; jl < jn; ++jl){
        const i64 j = qc + jl, J = j >> 3;
        if(I > J || i == j) continue;
        const i64 x = sg * lam_at(ch, S0, i, j);
        const i64 d = (i64) lt_locate(t, ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN);
        mine += d >= a && d < b;
        if(I < J){
          const i64 e = (i64) lt_locate(t, ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN);
          mine += e >= a && e < b;
        }
      }
    }
    u64 x = mine;
    for(int o = 1; o < 32; o <<= 1){
      const u64 y = __shfl_up_sync(0xFFFFFFFFu, x, o);
      if(lane >= (unsigned) o) x += y;
    }
    if(lane == 31) wsum[warp] = x;
    __syncthreads();
    if(threadIdx.x == 0){
      u64 tot = 0;
      for(int w = 0; w < S5_LANES * STR / 32; ++w){
        const u64 c = wsum[w];
        wsum[w] = tot;
        tot += c;
      }
      base = tot ? atomicAdd(cursor, tot) : 0;
    }
    __syncthreads();
    u64 p = base + wsum[warp] + x - mine;
    if(mine){
      for(int jl = 0; jl < jn; ++jl){
        const i64 j = qc + jl, J = j >> 3;
        if(I > J || i == j) continue;
        const i64 xv = sg * lam_at(ch, S0, i, j);
        const u64 kd = ((u64) (c1i + p2[j] + xv)) ^ SKEY_SIGN;
        const i64 d = (i64) lt_locate(t, kd);
        if(d >= a && d < b){
          pkeys[p] = kd;
          ppos[p] = ((u64) (ch.st + i) << 32) | (u64) (ch.st + j);
          ++p;
        }
        if(I < J){
          const u64 km = ((u64) (p1[j] + c2i + xv)) ^ SKEY_SIGN;
          const i64 e = (i64) lt_locate(t, km);
          if(e >= a && e < b){
            pkeys[p] = km;
            ppos[p] = ((u64) (ch.st + j) << 32) | (u64) (ch.st + i);
            ++p;
          }
        }
      }
    }
    __syncthreads();
  }
}

// brank_emit_l for exact mode: F read from the chunk's panel, key = fkey; skipped keys (0) are never emitted (the count sweep left
// them out of the run's buckets too)
extern "C" __global__ void __launch_bounds__(S5_LANES * STR) brank_emit_f(CHUNK_ARGS, SF_GRID_ARGS, i64 a, i64 b, u64 *cursor, u64 *pkeys,
                                                                          u64 *ppos){
  MAKE_CHUNK;
  __shared__ u64 wsum[S5_LANES * STR / 32], base;
  const int part = blockIdx.x % k;
  const LTab t = ltab(params, cellw, 0);
  const double *pa = av + ch.st, *pb = bv + ch.st;
  const int net = netv[0];
  const i64 end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for(i64 rb = reg0 + (i64) part * S5_LANES; rb < end; rb += (i64) k * S5_LANES){
    const i64 r = rb + lr;
    i64 qc = 0, i = 0;
    int jn = 0;
    if(r < end){
      qc = ch.cc[r];
      i = ch.r0[r] + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = r < end && i < ch.s;
    const double ai = in ? pa[i] : 0.0;
    const double *col = ch.F + (qc - ch.c0) * ch.s + i;
    u64 mine = 0;
    unsigned hit = 0;
    if(in){
      unsigned later = 0;
      for(int jl = 0; jl < jn; ++jl){
        const i64 j = qc + jl;
        if(i == j) continue;
        unsigned d = 0;
        const int st = fbucket_fast(t, net, ai, pb[j], col[(i64) jl * ch.s], d);
        if(st == 1 && (i64) d >= a && (i64) d < b) hit |= 1u << jl;
        else if(st == 2) later |= 1u << jl;
      }
      while(later){
        const int jl = __ffs(later) - 1;
        later &= later - 1;
        unsigned d;
        if(fbucket_exact(t, net, ai, pb[qc + jl], col[(i64) jl * ch.s], d) && (i64) d >= a && (i64) d < b) hit |= 1u << jl;
      }
      mine = __popc(hit);
    }
    u64 x = mine;
    for(int o = 1; o < 32; o <<= 1){
      const u64 y = __shfl_up_sync(0xFFFFFFFFu, x, o);
      if(lane >= (unsigned) o) x += y;
    }
    if(lane == 31) wsum[warp] = x;
    __syncthreads();
    if(threadIdx.x == 0){
      u64 tot = 0;
      for(int w = 0; w < S5_LANES * STR / 32; ++w){
        const u64 c = wsum[w];
        wsum[w] = tot;
        tot += c;
      }
      base = tot ? atomicAdd(cursor, tot) : 0;
    }
    __syncthreads();
    u64 p = base + wsum[warp] + x - mine;
    while(hit){
      const int jl = __ffs(hit) - 1;
      hit &= hit - 1;
      const i64 j = qc + jl;
      pkeys[p] = fkey(net, ai, pb[j], col[(i64) jl * ch.s]);
      ppos[p] = ((u64) (ch.st + i) << 32) | (u64) (ch.st + j);
      ++p;
    }
    __syncthreads();
  }
}

// Narrow ranking passes (fine4): buckets 1 .. nb of the table only (the catch-alls are ranked apart), each cut so a fine bucket spans
// at most 2^32 keys; a key is kept as its 32 low bits within its fine bucket (all keys of a fine bucket share the bits above, so the
// low bits order them as the keys do), with 32-bit pool places: about half the bytes per key of fine3, so about half the passes
__device__ __forceinline__ i64 fp_fine4(const LTab &t, const FPass &p, i64 a, i64 b, u64 foff, u64 fbase, u64 key, unsigned &low){
  if(key < t.lo) return -1;
  const u64 x = key - t.lo, c = x >> t.cshift;
  if(c >= t.ncoarse) return -1;
  const unsigned w = __ldg(t.cw + c);
  const int sh = (int) (w >> 16);
  const u64 xm = x & t.mask;
  const i64 d = (i64) ((w & 0xFFFFu) + (xm >> sh));
  if(d < a || d >= b) return -1;
  const u64 within = sh ? (xm & (((u64) 1 << sh) - 1)) : 0;
  const u64 idx = foff + (u64) (d - a);
  const int kk = p.fk[idx], wb = sh - kk;
  low = (unsigned) (wb >= 64 ? within : (within & (((u64) 1 << wb) - 1)));
  return (i64) (fbase + p.fstart[idx] + (kk ? (within >> wb) : 0));
}

// A catch-all key (below the table's lo: segment 0; past its last coarse cell: segment 1, from cak + seg1) with its cell pair, kept
// for its own exact ranking
__device__ __forceinline__ void catch_all(const LTab &t, u64 key, u64 pair, u64 *cak, u64 *cap, u64 *cacur, u64 seg1){
  if(key < t.lo){
    const u64 s = atomicAdd(cacur, 1ULL);
    cak[s] = key;
    cap[s] = pair;
  } else if(((key - t.lo) >> t.cshift) >= t.ncoarse){
    const u64 s = seg1 + atomicAdd(cacur + 1, 1ULL);
    cak[s] = key;
    cap[s] = pair;
  }
}

extern "C" __global__ void __launch_bounds__(S5_LANES * STR) fine4_count_l(CHUNK_ARGS, S4_GRID_ARGS, FPASS_ARGS, int place,
                                                                           unsigned *fcnt, unsigned *fcur, unsigned *pool, int ca, u64 *cak,
                                                                           u64 *cap, u64 *cacur, u64 seg1){
  MAKE_CHUNK;
  MAKE_FPASS;
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const i64 a = fp.d0[g], b = fp.d1[g];
  if(a >= b && !ca) return;
  const u64 foff = fp.foff[g], fbase = fp.fbase[g];
  const LTab t = ltab(params, cellw, g);
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  for(i64 r = reg0 + (i64) part * S5_LANES + lr; r < end; r += (i64) k * S5_LANES){
    const i64 q0 = ch.r0[r], qc = ch.cc[r], i = q0 + il;
    if(i >= ch.s) continue;
    const i64 I = i >> 3, c1i = p1[i], c2i = p2[i];
    const int jn = (int) min((i64) STC, ch.c1 - qc);
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      if(I > J || i == j) continue;
      const i64 x = sg * lam_at(ch, S0, i, j);
      unsigned lo;
      const u64 kd = ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN;
      const i64 f = fp_fine4(t, fp, a, b, foff, fbase, kd, lo);
      if(f >= 0){
        if(place) pool[atomicAdd(fcur + f, 1u)] = lo;
        else atomicAdd(fcnt + f, 1u);
      }
      if(ca) catch_all(t, kd, ((u64) (ch.st + i) << 32) | (u64) (ch.st + j), cak, cap, cacur, seg1);
      if(I < J){
        const u64 km = ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN;
        const i64 e = fp_fine4(t, fp, a, b, foff, fbase, km, lo);
        if(e >= 0){
          if(place) pool[atomicAdd(fcur + e, 1u)] = lo;
          else atomicAdd(fcnt + e, 1u);
        }
        if(ca) catch_all(t, km, ((u64) (ch.st + j) << 32) | (u64) (ch.st + i), cak, cap, cacur, seg1);
      }
    }
  }
}

__device__ __forceinline__ unsigned fine_rank32(const unsigned *pool, unsigned a, unsigned b, unsigned k){
  while(a < b){
    const unsigned m = (a + b) >> 1;
    if(pool[m] < k) a = m + 1;
    else b = m;
  }
  return a;
}

extern "C" __global__ void __launch_bounds__(S5_LANES * STR) fine4_rank_l(CHUNK_ARGS, S4_GRID_ARGS, FPASS_ARGS, const unsigned *fpos,
                                                                          const u64 *below, const u64 *pbase, const unsigned *pool,
                                                                          u64 *rsum, u64 *csum, int count, FNEXT_ARGS, unsigned *nfcnt){
  MAKE_CHUNK;
  MAKE_FPASS;
  MAKE_FNEXT;
  __shared__ u64 sd[S5_LANES][STC], sm[S5_LANES][STC];
  const int g = blockIdx.x / k, part = blockIdx.x % k;
  const i64 a = fp.d0[g], b = fp.d1[g], na = count ? fn.d0[g] : 0, nb_ = count ? fn.d1[g] : 0;
  const bool rk = a < b, ct = na < nb_;
  if(!rk && !ct) return;
  const u64 foff = fp.foff[g], fbase = fp.fbase[g], xfoff = count ? fn.foff[g] : 0, xfbase = count ? fn.fbase[g] : 0;
  const u64 bel = rk ? below[g] - pbase[g] : 0;
  const LTab t = ltab(params, cellw, g);
  const i64 *p1 = c1v + g * n + ch.st, *p2 = c2v + g * n + ch.st, sg = sgnv[g];
  u64 *rs = rsum + (i64) g * n + ch.st, *cs = csum + (i64) g * n + ch.st;
  const i64 S0 = ch.J0 * (ch.J0 + 1) / 2, end = reg0 + nreg;
  const int lr = threadIdx.x / STR, il = threadIdx.x % STR;
  const unsigned lane = threadIdx.x & 31;
  for(i64 rb = reg0 + (i64) part * S5_LANES; rb < end; rb += (i64) k * S5_LANES){
    const i64 r = rb + lr;
    const bool reg = r < end;
    if(il < STC){
      sd[lr][il] = 0;
      sm[lr][il] = 0;
    }
    __syncthreads();
    i64 qc = 0, i = 0;
    int jn = 0;
    if(reg){
      qc = ch.cc[r];
      i = ch.r0[r] + il;
      jn = (int) min((i64) STC, ch.c1 - qc);
    }
    const bool in = reg && i < ch.s;
    const i64 I = i >> 3, c1i = in ? p1[i] : 0, c2i = in ? p2[i] : 0;
    u64 rd = 0, cm = 0;
    for(int jl = 0; jl < jn; ++jl){
      const i64 j = qc + jl, J = j >> 3;
      u64 xd = 0, xm = 0;
      if(in && I <= J && i != j){
        const i64 x = sg * lam_at(ch, S0, i, j);
        const u64 kd = ((u64) (c1i + p2[j] + x)) ^ SKEY_SIGN;
        unsigned lo;
        if(rk){
          const i64 f = fp_fine4(t, fp, a, b, foff, fbase, kd, lo);
          if(f >= 0) xd = bel + fine_rank32(pool, fpos[f], fpos[f + 1], lo);
        }
        if(ct){
          const i64 f = fp_fine4(t, fn, na, nb_, xfoff, xfbase, kd, lo);
          if(f >= 0) atomicAdd(nfcnt + f, 1u);
        }
        if(I < J){
          const u64 km = ((u64) (p1[j] + c2i + x)) ^ SKEY_SIGN;
          if(rk){
            const i64 f = fp_fine4(t, fp, a, b, foff, fbase, km, lo);
            if(f >= 0) xm = bel + fine_rank32(pool, fpos[f], fpos[f + 1], lo);
          }
          if(ct){
            const i64 f = fp_fine4(t, fn, na, nb_, xfoff, xfbase, km, lo);
            if(f >= 0) atomicAdd(nfcnt + f, 1u);
          }
        }
      }
      rd += xd;
      cm += xm;
      const u64 wd = redux40(xd), wm = redux40(xm);
      if(lane == 0){
        if(wd) atomicAdd(&sd[lr][jl], wd);
        if(wm) atomicAdd(&sm[lr][jl], wm);
      }
    }
    __syncthreads();
    if(il < STC && il < jn){
      if(sd[lr][il]) atomicAdd(cs + qc + il, sd[lr][il]);
      if(sm[lr][il]) atomicAdd(rs + qc + il, sm[lr][il]);
    }
    if(in){
      if(rd) atomicAdd(rs + i, rd);
      if(cm) atomicAdd(cs + i, cm);
    }
    __syncthreads();
  }
}

// fine_sort_small / fine_sort_mid on 32-bit pool entries (FSORT4_CTA keys in shared memory)
#define FSORT4_CTA 4096
extern "C" __global__ void fine4_sort_small(const unsigned *fpos, i64 nf, unsigned *pool, unsigned *mid, unsigned *nmid, unsigned *big,
                                            unsigned *nbig){
  const i64 w = ((i64) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const unsigned lane = threadIdx.x & 31;
  if(w >= nf) return;
  const unsigned a = fpos[w], n = fpos[w + 1] - a;
  if(n < 2) return;
  if(n > 32){
    if(lane == 0){
      if(n <= FSORT4_CTA) mid[atomicAdd(nmid, 1u)] = (unsigned) w;
      else big[atomicAdd(nbig, 1u)] = (unsigned) w;
    }
    return;
  }
  unsigned x = lane < n ? pool[a + lane] : 0xFFFFFFFFu;
  for(int kk = 2; kk <= 32; kk <<= 1){
    for(int j = kk >> 1; j > 0; j >>= 1){
      const unsigned y = __shfl_xor_sync(0xFFFFFFFFu, x, j);
      const bool up = (lane & kk) == 0, low = (lane & j) == 0;
      x = (low == up) ? min(x, y) : max(x, y);
    }
  }
  if(lane < n) pool[a + lane] = x;
}

extern "C" __global__ void __launch_bounds__(256) fine4_sort_mid(const unsigned *fpos, const unsigned *mid, unsigned *pool){
  __shared__ unsigned s[FSORT4_CTA];
  const unsigned w = mid[blockIdx.x];
  const unsigned a = fpos[w], n = fpos[w + 1] - a;
  unsigned m = 64;
  while(m < n) m <<= 1;
  for(unsigned q = threadIdx.x; q < m; q += blockDim.x) s[q] = q < n ? pool[a + q] : 0xFFFFFFFFu;
  __syncthreads();
  for(unsigned kk = 2; kk <= m; kk <<= 1){
    for(unsigned j = kk >> 1; j > 0; j >>= 1){
      for(unsigned q = threadIdx.x; q < m; q += blockDim.x){
        const unsigned p = q ^ j;
        if(p > q){
          const bool up = (q & kk) == 0;
          const unsigned x = s[q], y = s[p];
          if((x > y) == up){
            s[q] = y;
            s[p] = x;
          }
        }
      }
      __syncthreads();
    }
  }
  for(unsigned q = threadIdx.x; q < n; q += blockDim.x) pool[a + q] = s[q];
}
