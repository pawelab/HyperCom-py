// grid_common.h: what the grid kernels (score.h, screen.h) and the blocks made for them (influence.h) share: the within-sample blocks
// of the cell x cell grids, the grid entries Q and their order-preserving keys, the SSE control word the worker threads take over,
// and the checks of the arguments (they throw std::invalid_argument; the host turns it into its own error). Internals: hc::detail.
#ifndef HYPERCOM_GRID_COMMON_H
#define HYPERCOM_GRID_COMMON_H

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "HyperCom must not be compiled with -ffast-math or -ffinite-math-only: its NaN and Inf checks would be removed"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "compat.h"
#include "f2.h"
#include "keys.h"

namespace hc {
namespace detail {

// A row's rank sum adds at most (cells of its sample) ranks below K (all within-sample entries): it fits uint64 while their product
// stays below this, 2^63 less a margin
const double RANK_SUM_MAX = 9.2e18;
const uint16_t SKIP = 0xFFFF;           // bucket id of a skipped entry (the diagonal, 0, NaN)
const size_t IDS_MAX = 65533;           // at most this many buckets, so the ids 0..nb + 1 (with the two catch-alls) stay below SKIP
const size_t SAMPLE_STEP = 61;          // bucket bounds from every 61st entry of a block (or a sparser step for big grids)
const uint64_t SIGN = (uint64_t) 1 << 63;  // memory mode: flips a key's int64 to an order-preserving uint64

// The errors' advice when memory mode cannot take the data (the host may append its own memory argument)
const char *const EXACT_ADVICE = "use the exact kernels (give more memory)";

// The SSE control word (rounding, denormals) of the calling thread, given to the workers so that Q's divisions round as on it
inline unsigned get_mxcsr(){
#ifdef HYPERCOM_X86
  return _mm_getcsr();
#else
  return 0;
#endif
}

inline void set_mxcsr(unsigned m){
#ifdef HYPERCOM_X86
  _mm_setcsr(m);
#else
  (void) m;
#endif
}

#ifndef HYPERCOM_MSVC
typedef double v2d __attribute__((vector_size(16)));  // two doubles, one SSE2 instruction
#endif

// An order-preserving key of a double: unsigned order of the keys = numeric order of the values
inline uint64_t sortable_key(double v){
  uint64_t u;
  std::memcpy(&u, &v, sizeof u);
  return (u >> 63) ? ~u : (u | ((uint64_t) 1 << 63));
}

inline int bit_width(uint64_t x){
  return x ? 64 - hc::clz64(x) : 0;
}

// A score as one correctly rounded division of its exact integer rank sum, (sum of min rank - 1) / (count x (K - 1)); exact operands
// while count x K < 2^53 (a sum fits uint64 while the cells of a sample, cubed, stay below 2^64: 2.6 million cells). A score of no
// entries (0 / 0) is the NaN x86 makes, sign bit set: arm64's 0 / 0 clears it, so the division alone would differ there
inline double rank_mean(uint64_t sum, uint64_t cnt, double denom){
  const double d = (double) cnt * denom;
  if(sum == 0 && d == 0){
    const uint64_t nan_bits = (uint64_t) 0xFFF8 << 48;
    double v;
    std::memcpy(&v, &nan_bits, sizeof v);
    return v;
  }
  return (double) sum / d;
}

// An entry the grids leave out: the diagonal, 0 and NaN
inline bool skipped(size_t ii, size_t jj, double v){
  return ii == jj || v == 0 || std::isnan(v);
}

// Q[k] = (a[k] * bj) / f[k] for k < m, two at a time: the same doubles as R's (a * b) / F
inline void make_q(const double *a, double bj, const double *f, size_t m, double *q){
  size_t k = 0;
#ifdef HYPERCOM_MSVC
  const __m128d b2 = _mm_set1_pd(bj);
  for(; k + 2 <= m; k += 2) _mm_storeu_pd(q + k, _mm_div_pd(_mm_mul_pd(_mm_loadu_pd(a + k), b2), _mm_loadu_pd(f + k)));
#else
  const v2d b2 = {bj, bj};
  for(; k + 2 <= m; k += 2){
    v2d av, fv;
    std::memcpy(&av, a + k, sizeof av);
    std::memcpy(&fv, f + k, sizeof fv);
    const v2d qv = (av * b2) / fv;
    std::memcpy(q + k, &qv, sizeof qv);
  }
#endif
  for(; k < m; ++k) q[k] = (a[k] * bj) / f[k];
}

// The cells of each within-sample block, by their position 0..n-1: samples ascending (ids 1..n, checked by the caller with
// check_samples; checked here too), empty samples skipped, the cells of a sample in the given order. The blocks F[cells, cells]
// follow one another column-major in this order.
inline std::vector<std::vector<int>> sample_blocks(const int *sample, size_t n){
  int n_samples = 0;
  for(size_t k = 0; k < n; ++k){
    if(sample[k] < 1 || (size_t) sample[k] > n) throw std::invalid_argument("sample ids must be whole numbers from 1 to the number of cells");
    n_samples = std::max(n_samples, sample[k]);
  }
  std::vector<std::vector<int>> members(n_samples);
  for(size_t k = 0; k < n; ++k) members[sample[k] - 1].push_back((int) k);
  members.erase(std::remove_if(members.begin(), members.end(), [](const std::vector<int> &m){ return m.empty(); }), members.end());

  return members;
}

// Throws (what: the error's prefix) unless every sample id is in 1..n (n cells: at most n samples)
inline void check_samples(const int *sample, size_t n, const char *what){
  for(size_t k = 0; k < n; ++k){
    if(sample[k] < 1 || (size_t) sample[k] > n){
      throw std::invalid_argument(std::string(what) + ": sample ids must be whole numbers from 1 to the number of cells");
    }
  }
}

// Memory mode: throws (what: the error's prefix) unless Λ (nbytes bytes; base, toff of nbase and ntoff blocks, from the host's lambda
// tiles, made at p fractional bits) has every tile of blocks of the given sizes inside bytes, with the slack get48 reads past the last
// slot, and D (nD, one per cell), A (nA entries) and B (nB) are positive and finite (their logs are taken)
inline void check_lambda(size_t nbytes, size_t nbase, const double *toff, size_t ntoff, const double *D, size_t nD, const double *A,
                         size_t nA, const double *B, size_t nB, const std::vector<size_t> &sizes, size_t n, int p, const char *what){
  const std::string w(what);
  if(p < 0 || p > f2::KEY_BITS_MAX) throw std::invalid_argument(w + ": p must be from 0 to 48 (the default is 44)");
  if(nD != n) throw std::invalid_argument(w + ": D needs one value per cell");
  for(size_t k = 0; k < n; ++k){
    if(!(D[k] > 0) || !std::isfinite(D[k])) throw std::invalid_argument(w + ": D (each cell's row sum in the adjacency) must be positive and finite");
  }
  for(size_t k = 0; k < nA; ++k){
    if(!(A[k] > 0) || !std::isfinite(A[k])) throw std::invalid_argument(w + ": memory mode needs every value of A to be positive and finite; " + EXACT_ADVICE);
  }
  for(size_t k = 0; k < nB; ++k){
    if(!(B[k] > 0) || !std::isfinite(B[k])) throw std::invalid_argument(w + ": memory mode needs every value of B to be positive and finite; " + EXACT_ADVICE);
  }
  const size_t nblocks = sizes.size();
  if(nbase != nblocks || ntoff != nblocks){
    throw std::invalid_argument(w + ": the memory-mode data (lambda) were made for other samples; make them again for these cells");
  }
  for(size_t blk = 0; blk < nblocks; ++blk){
    const double T = std::ceil((double) sizes[blk] / f2::TILE);
    if(!(toff[blk] >= 0) || toff[blk] != std::floor(toff[blk]) ||
       toff[blk] + (double) f2::TILE_BYTES * (T * (T + 1) / 2) + f2::SLACK > (double) nbytes){
      throw std::invalid_argument(w + ": the memory-mode data (lambda) are shorter than these samples need; make them again for these "
                                      "cells");
    }
  }
}

}  // namespace detail
}  // namespace hc

#endif
