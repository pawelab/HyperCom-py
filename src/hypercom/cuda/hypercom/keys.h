// keys.h: what the CPU kernels and the GPU's share, written once for both: the grid entries' order-preserving keys, the bucket of a
// key in a coarse-cell bucket table, the byte offset of an entry in Lambda's tiles, and IEEE double division in integers. The GPU kernels
// (gpu/*.cuh, CUDA compiled at run time by NVRTC in the Python port; R never compiles them) include this header as the C++ does.
// Integer operations only: every compiler and device gives the same bits.
#ifndef HYPERCOM_KEYS_H
#define HYPERCOM_KEYS_H

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define HC_HD __host__ __device__ __forceinline__
#else
#define HC_HD inline
#endif

#ifdef __CUDACC_RTC__
namespace hc {
typedef unsigned long long u64;
typedef long long i64;
}
#else
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
namespace hc {
typedef uint64_t u64;
typedef int64_t i64;
#if !defined(_MSC_VER) || defined(__clang__)
__extension__ typedef unsigned __int128 u128;  // __extension__ keeps -pedantic quiet
#endif
}
#endif

namespace hc {

// The high 64 bits of a b
HC_HD u64 umulhi(u64 a, u64 b){
#if defined(__CUDA_ARCH__)
  return __umul64hi(a, b);
#elif defined(_MSC_VER) && !defined(__clang__)
  return __umulh(a, b);
#else
  return (u64) (((u128) a * b) >> 64);
#endif
}

// floor((2^128 - 1) / d) - 2^64 for d >= 2^63 (Moller and Granlund, Improved division by invariant integers, 2011, Algorithm 3).
// v0 = floor((2^19 - 3 2^8) / d9) by one correctly rounded float division: a non-integer quotient is at least 1/511 from the next
// integer, far above float rounding, so it is never off by one
HC_HD u64 mg_recip(u64 d){
  const u64 d0 = d & 1, d9 = d >> 55, d40 = (d >> 24) + 1, d63 = (d >> 1) + d0;
#if defined(__CUDA_ARCH__)
  const u64 v0 = (u64) __fdiv_rn(523520.0f, (float) (unsigned) d9);
#else
  const u64 v0 = (u64) (523520.0f / (float) (unsigned) d9);
#endif
  const u64 v1 = (v0 << 11) - ((v0 * v0 * d40) >> 40) - 1;
  const u64 v2 = (v1 << 13) + ((v1 * (((u64) 1 << 60) - v1 * d40)) >> 47);
  const u64 e = ((v2 >> 1) & ((u64) 0 - d0)) - v2 * d63;
  const u64 v3 = (umulhi(v2, e) >> 1) + (v2 << 31);
  const u64 lo = v3 * d, lo2 = lo + d, hi2 = umulhi(v3, d) + (lo2 < lo ? 1 : 0);
  return v3 - hi2 - d;
}

// A double with bits b is normal (not 0, subnormal, Inf or NaN)
HC_HD bool normal_bits(u64 b){
  const u64 e = (b >> 52) & 0x7FF;
  return e != 0 && e != 0x7FF;
}

// The bits of the double x / f rounded to nearest even, from the bits of two normal doubles: the 53-bit significands' quotient to 54
// bits with its exact remainder (Moller and Granlund's 2-by-1 division, Algorithm 4), then the rounding. False when the quotient is
// not a normal double (the caller divides in floating point then). The same bits as IEEE division: checked against the GPU's
// __ddiv_rn on 3.2e9 random operands and every entry of real grids.
HC_HD bool div_bits(u64 bx, u64 bf, u64 *out){
  const u64 M52 = ((u64) 1 << 52) - 1;
  const u64 ex = (bx >> 52) & 0x7FF, ef = (bf >> 52) & 0x7FF;
  const u64 mx = (bx & M52) | ((u64) 1 << 52), mf = (bf & M52) | ((u64) 1 << 52);
  const u64 d = mf << 11, v = mg_recip(d);
  const bool ge = mx >= mf;
  const u64 u1 = ge ? mx : mx << 1;
  i64 E = (i64) ex - (i64) ef + (ge ? 1023 : 1022);
  const u64 q0 = v * u1;
  u64 q1 = umulhi(v, u1) + u1 + 1;
  u64 r = (u64) 0 - q1 * d;
  if(r > q0){
    q1 -= 1;
    r += d;
  }
  if(r >= d){
    q1 += 1;
    r -= d;
  }
  u64 Q = q1 >> 1;
  if((q1 & 1) && (r != 0 || (Q & 1))) ++Q;
  if(Q == ((u64) 1 << 53)){
    Q = (u64) 1 << 52;
    ++E;
  }
  if(E < 1 || E > 2046) return false;
  *out = (((bx ^ bf) >> 63) << 63) | ((u64) E << 52) | (Q & M52);
  return true;
}

// Leading zero bits of x != 0
HC_HD int clz_bits(u64 x){
#if defined(__CUDA_ARCH__)
  return __clzll((long long) x);
#elif defined(_MSC_VER) && !defined(__clang__)
  unsigned long k;
  _BitScanReverse64(&k, x);
  return 63 - (int) k;
#else
  return __builtin_clzll(x);
#endif
}

// f2::fixlog52 (2^52 ln(x) of a positive finite double, rounded, from integers alone) on 64-bit halves with umulhi, for the GPU:
// the same integers as f2.h's (the driver checks every exponent)
HC_HD i64 fixlog52_bits(u64 u){
  const u64 LN2 = 0xB17217F7D1CF79ACULL, M52 = ((u64) 1 << 52) - 1;
  int e = (int) ((u >> 52) & 0x7FF);
  u64 frac = u & M52;
  if(e == 0){
    const int sh = clz_bits(frac) - 11;
    frac = (frac << sh) & M52;
    e = 1 - sh;
  }
  u64 y = (((u64) 1 << 52) | frac) << 10, f = 0;
  for(int k = 0; k < 54; ++k){
    y = ((y * y) >> 62) | (umulhi(y, y) << 2);
    f <<= 1;
    if(y >> 63){
      y >>= 1;
      f |= 1;
    }
  }
  const u64 t = ((f * LN2) >> 54) | (umulhi(f, LN2) << 10);
  const int x = e - 1023;
  const u64 ax = (u64) (x < 0 ? -(i64) x : (i64) x);
  u64 lo = ax * LN2, hi = umulhi(ax, LN2);
  if(x < 0){
    lo = ~lo + 1;
    hi = ~hi + (lo == 0 ? 1 : 0);
  }
  lo += t;
  hi += lo < t ? 1 : 0;
  lo += (u64) 1 << 11;
  hi += lo < ((u64) 1 << 11) ? 1 : 0;
  return (i64) ((lo >> 12) | (hi << 52));
}

// The bucket of key k in a table of coarse cells of 2^cshift keys from lo, each cut into sub-buckets of 2^shift keys from its first
// bucket base (cells(c, base, shift)); 0 below lo, nb + 1 past the last cell
template <class Cells> HC_HD u64 bucket_of(u64 k, u64 lo, int cshift, u64 mask, u64 ncoarse, u64 nb, const Cells &cells){
  if(k < lo) return 0;
  const u64 x = k - lo, c = x >> cshift;
  if(c >= ncoarse) return nb + 1;
  u64 base, shift;
  cells(c, base, shift);
  return base + ((x & mask) >> shift);
}

// Byte offset in its block of Lambda's entry (i, j) of a tile at or above the diagonal tiles (i / 8 <= j / 8): tiles of 8 x 8 entries of 6
// bytes, tile (I, J) at 384 (J (J + 1) / 2 + I), entries column-major within it
HC_HD u64 tile_offset48(u64 i, u64 j){
  const u64 I = i >> 3, J = j >> 3;
  return 384 * (J * (J + 1) / 2 + I) + 6 * (8 * (j & 7) + (i & 7));
}

}  // namespace hc

// An order-preserving key from the bits u of a double: ~u if negative, else u | sign bit (unsigned order = numeric order)
HC_HD hc::u64 flip_key(hc::u64 u){
  return u ^ ((hc::u64) ((hc::i64) u >> 63) | ((hc::u64) 1 << 63));
}

// The double with bits u is 0 or NaN (one compare: +Inf's bits shifted left lie between those of 0, which wrap to the top, and NaN)
HC_HD bool zero_or_nan(hc::u64 u){
  return (u << 1) - 1 >= ((hc::u64) 0x7FF0000000000000ULL << 1);
}

#endif
