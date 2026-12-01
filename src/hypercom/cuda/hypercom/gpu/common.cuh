// gpu/common.cuh: what grid.cuh and sweep.cuh share (CUDA, compiled at run time by NVRTC in the Python port): integer types, the
// keys' sign bit, the division of the exact keys, warp sums, the bucket of a key.
#ifndef HYPERCOM_GPU_COMMON_CUH
#define HYPERCOM_GPU_COMMON_CUH
#include "hypercom/keys.h"
typedef unsigned long long u64;
typedef long long i64;
#define KEY_SIGN 0x8000000000000000ULL
#define LAM_UNSET ((i64) 0x8000000000000000LL)

// RN(x / y) as bits: the integer division when both are normal and so is the quotient, else the FP64 one (the same bits)
__device__ __forceinline__ u64 div_bits_rn(double x, double y){
  const u64 bx = (u64) __double_as_longlong(x), by = (u64) __double_as_longlong(y);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(by) && hc::div_bits(bx, by, &q)) return q;
  return (u64) __double_as_longlong(__ddiv_rn(x, y));
}

// RN(RN(a b) / f) as bits, the exact keys' quotient: with INTDIV (set by the host on cards with slow FP64) the integer division when
// both are normal, else the FP64 one; the same bits either way
#ifndef INTDIV
#define INTDIV 1
#endif
__device__ __forceinline__ u64 quot_bits(double a, double b, double f){
  const double x = __dmul_rn(a, b);
#if INTDIV
  const u64 bx = (u64) __double_as_longlong(x), bf = (u64) __double_as_longlong(f);
  u64 q;
  if(hc::normal_bits(bx) && hc::normal_bits(bf) && hc::div_bits(bx, bf, &q)) return q;
#endif
  return (u64) __double_as_longlong(__ddiv_rn(x, f));
}

__device__ __forceinline__ u64 warp_sum(u64 v){
  for(int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  return v;
}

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

// A tile of 32 rows from i0 x 32 columns from j0 (columns below cend) of a within-sample block of F made from the factors, the core's
// fill_block (influence.h) entry for entry: F(i, j) = rc * (the sum over node m_i's hyperedges, ascending, of Y * Z[e, m_j]) +
// (r rs[m_j]) / delta[m_j] on the diagonal, by separate IEEE operations in the core's order. A CTA of 256 threads: each warp 4 rows,
// lanes the columns (hyperedge-major Z, neighbouring reads); written column-major from column c0 (out[(j - c0) s + i]) through
// shared memory, so the writes are neighbouring too.
__device__ __forceinline__ void fill_tile(const int *cell, i64 s, i64 c0, i64 cend, i64 i0, i64 j0, const i64 *nptr, const int *nedge,
                                          const double *ny, const double *Zen, i64 N, const double *rs, const double *delta, double r,
                                          double rc, double *out){
  __shared__ double tile[32][33];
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
      if(mi == mj) f = __dadd_rn(f, __longlong_as_double((long long) div_bits_rn(__dmul_rn(r, rs[mj]), delta[mj])));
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

// One entry of Lambda made from the factors, the arithmetic of the core's influence_lambda (influence.h): F(row, other) = rc * (the
// sum over node m_row's hyperedges, ascending, of Y * Z[e, m_other]) by separate IEEE multiplies and adds in the core's order (every
// lane of the CTA sums, so lanes that want no entry keep the warp together), f = F / D_other and fixlog52(f). Pass 0 (row i, lane j)
// keeps it at the entry's slot; pass 1 (row j, lane i) adds it, keeps Lambda = -round_shift(sum, sh + 1) and the least and largest
// (mm). slot0 + tile_offset48(i, j) / 6 is the entry's slot in lam; *bad counts entries whose f is not positive and finite.
__device__ __forceinline__ void lambda_entry(int pass, const int *cell, i64 row, i64 other, bool want, i64 slot0, const i64 *nptr,
                                             const int *nedge, const double *ny, const double *Zen, i64 N, const double *Dn, double rc,
                                             int sh, i64 *lam, i64 *mm, unsigned *bad){
  const int mr = cell[row], mo = want ? cell[other] : cell[row];
  double acc = 0.0;
  for(i64 k = nptr[mr]; k < nptr[mr + 1]; ++k){
    const double z = Zen[(i64) nedge[k] * N + mo];
    acc = __dadd_rn(acc, __dmul_rn(ny[k], z));
  }
  if(!want) return;
  const double F = __dmul_rn(rc, acc);
  const double f = __longlong_as_double((long long) div_bits_rn(F, Dn[other]));
  if(!(f > 0) || !(f < 1.0 / 0.0)){
    atomicAdd(bad, 1u);
    return;
  }
  const i64 fl = hc::fixlog52_bits((u64) __double_as_longlong(f));
  const i64 i = pass == 0 ? row : other, j = pass == 0 ? other : row;
  const i64 slot = slot0 + (i64) (hc::tile_offset48(i, j) / 6);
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

// The bucket of key (keys.h's bucket_of, as the CPU's screening finds it) in the table of cell_base / cell_shift
__device__ __forceinline__ i64 locate(u64 key, u64 lo, i64 cshift, u64 mask, i64 ncoarse, const u64 *cell_base, const u64 *cell_shift,
                                      i64 nb){
  return (i64) hc::bucket_of(key, lo, (int) cshift, mask, (u64) ncoarse, (u64) nb, [&](u64 c, u64 &base, u64 &shift){
    base = cell_base[c];
    shift = cell_shift[c];
  });
}

#endif
