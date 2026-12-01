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

// The bucket of key (keys.h's bucket_of, as the CPU's screening finds it) in the table of cell_base / cell_shift
__device__ __forceinline__ i64 locate(u64 key, u64 lo, i64 cshift, u64 mask, i64 ncoarse, const u64 *cell_base, const u64 *cell_shift,
                                      i64 nb){
  return (i64) hc::bucket_of(key, lo, (int) cshift, mask, (u64) ncoarse, (u64) nb, [&](u64 c, u64 &base, u64 &shift){
    base = cell_base[c];
    shift = cell_shift[c];
  });
}

#endif
