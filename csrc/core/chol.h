// chol.h: the inverse of a symmetric positive definite matrix (woodbury's hyperedge matrix C, influence.h) without LAPACK
//
// spd_inverse replaces LAPACK's dpotrf + dpocon + dpotri, so C^-1, and with it the influence matrix, is the same to the bit in R and
// Python and with any BLAS. Three steps on the lower triangle, as LAPACK's, in tiles on worker threads (threads.h):
//   1. Cholesky C = L L' (right-looking, PANEL columns at a time),
//   2. W = L^-1 (forward substitution, four columns at a time),
//   3. C^-1 = W' W (lower triangle, mirrored).
// Every entry is one sum in a fixed order, terms by ascending index: step 1 L_ij = (C_ij - sum_{p < j} L_ip L_jp) / L_jj (and
// L_jj = sqrt(C_jj - sum_{p < j} L_jp^2)), step 2 W_ij = (delta_ij - sum_{j <= p < i} L_ip W_pj) / L_ii, step 3 C^-1_ij =
// sum_{k >= i} W_ki W_kj. So the result does not depend on the thread count or the tile sizes. Products and sums are rounded
// separately (no FMA, as influence.h), in SSE2 on x86-64 and plain C++ elsewhere, which round alike.
// The reciprocal condition number in the 1-norm is exact, 1 / (|C|_1 |C^-1|_1) (LAPACK's dpocon estimates it).
// Cost about E^3 flops (a third per step) and E^2 doubles besides C (L and W packed four rows or columns at a time).
//
// Internal linkage: include this header in one translation unit of the host (with influence.h).
#ifndef HYPERCOM_CHOL_H
#define HYPERCOM_CHOL_H

#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>
#include "compat.h"
#include "threads.h"

namespace hc {

// The result of spd_inverse: positive_definite false when step 1 met a pivot <= 0 or NaN at column `column` (1-based, as LAPACK's
// info), C then undefined; rcond the reciprocal condition number of C in the 1-norm (0 when C^-1 is not finite)
struct SpdInverse {
  bool positive_definite;
  size_t column;
  double rcond;
};

namespace detail {
namespace {

const size_t CHOL_PANEL = 128;          // step 1: columns per panel, a multiple of 4
const size_t CHOL_TILE = 8;             // steps 1 and 3: 4 x 4 blocks per side of a task's tile

// acc (4 x 4, column-major) +- a b' over n steps: a, b four doubles a step (rows, columns), each entry summed in step order
template <bool ADD> inline void tile4(const double *a, const double *b, size_t n, double *acc){
#ifdef HYPERCOM_X86
  __m128d c[8];
  for(size_t u = 0; u < 8; ++u) c[u] = _mm_loadu_pd(acc + 2 * u);
  for(size_t p = 0; p < n; ++p, a += 4, b += 4){
    const __m128d lo = _mm_loadu_pd(a), hi = _mm_loadu_pd(a + 2);
    for(size_t u = 0; u < 4; ++u){
      const __m128d bu = _mm_load1_pd(b + u);
      if(ADD){
        c[2 * u] = _mm_add_pd(c[2 * u], _mm_mul_pd(lo, bu));
        c[2 * u + 1] = _mm_add_pd(c[2 * u + 1], _mm_mul_pd(hi, bu));
      } else {
        c[2 * u] = _mm_sub_pd(c[2 * u], _mm_mul_pd(lo, bu));
        c[2 * u + 1] = _mm_sub_pd(c[2 * u + 1], _mm_mul_pd(hi, bu));
      }
    }
  }
  for(size_t u = 0; u < 8; ++u) _mm_storeu_pd(acc + 2 * u, c[u]);
#else
  for(size_t p = 0; p < n; ++p, a += 4, b += 4){
    for(size_t u = 0; u < 4; ++u){
      for(size_t t = 0; t < 4; ++t){
        const double ab = a[t] * b[u];
        acc[t + 4 * u] = ADD ? acc[t + 4 * u] + ab : acc[t + 4 * u] - ab;
      }
    }
  }
#endif
}

// The lower triangle of an n x n grid of tiles, task t -> (row tile, column tile), row-major
inline void tri_pair(size_t t, size_t &I, size_t &J){
  I = (size_t) ((std::sqrt(8.0 * (double) t + 1) - 1) / 2);
  while(I * (I + 1) / 2 > t) --I;
  while((I + 1) * (I + 2) / 2 <= t) ++I;
  J = t - I * (I + 1) / 2;
}

// spd_inverse with the panel width as an argument (a multiple of 4), so the tests can check that it does not change the result
inline SpdInverse spd_inverse_panel(double *C, size_t E, int threads, InterruptFn check, size_t panel){
  if(E == 0) return SpdInverse{true, 0, 1.0};
  const size_t nb = (E + 3) / 4, E4 = 4 * nb;
  // L packed by row block: block b holds L[4b..4b+3, p] for p = 0..4b+3, four doubles a column (zero above the diagonal and past E)
  std::vector<double> PL(8 * nb * (nb + 1), 0.0);
  // W packed by column block: block b holds W[k, 4b..4b+3] for k = 4b..E4-1, four doubles a row (zero past E)
  std::vector<size_t> wofs(nb + 1, 0);
  for(size_t b = 0; b < nb; ++b) wofs[b + 1] = wofs[b] + 4 * (E4 - 4 * b);
  std::vector<double> PW(wofs[nb], 0.0);
  auto L = [&](size_t i, size_t p) -> double & { return PL[8 * (i / 4) * (i / 4 + 1) + 4 * p + i % 4]; };
  auto Lrow = [&](size_t b) { return PL.data() + 8 * b * (b + 1); };
  auto Wcol = [&](size_t b) { return PW.data() + wofs[b]; };

  double anorm = 0;
  for(size_t j = 0; j < E; ++j){
    double s = 0;
    for(size_t i = 0; i < j; ++i) s += std::fabs(C[j + i * E]);
    for(size_t i = j; i < E; ++i) s += std::fabs(C[i + j * E]);
    if(!(s <= anorm) && !std::isnan(anorm)) anorm = s;  // NaN stays
  }

  const size_t steps = (E + panel - 1) / panel;
  std::unique_ptr<std::atomic<size_t>[]> next(new std::atomic<size_t>[2 * steps + 2]);
  for(size_t k = 0; k < 2 * steps + 2; ++k) next[k].store(0);
  std::atomic<size_t> bad(0);
  const size_t nt = std::max<size_t>(1, std::min<size_t>((size_t) std::max(1, threads), nb));
  Stop stop(check);
  Barrier bar(nt);
  auto tasks = [&](std::atomic<size_t> &counter, size_t n, auto fn){
    for(size_t t; !stop.failed.load(std::memory_order_relaxed) && (t = counter.fetch_add(1)) < n; ) fn(t);
  };

  run_threads(nt, stop, [&](size_t w){
    for(size_t s = 0; s < steps; ++s){
      const size_t k0 = s * panel, k1 = std::min(E, k0 + panel), b1 = (k1 + 3) / 4;
      // the panel's diagonal tile, on one thread
      if(w == 0){
        for(size_t j = k0; j < k1 && bad.load() == 0; ++j){
          double d = C[j + j * E];
          for(size_t p = k0; p < j; ++p) d -= L(j, p) * L(j, p);
          if(!(d > 0)){
            bad.store(j + 1);
            break;
          }
          const double ljj = std::sqrt(d);
          L(j, j) = ljj;
          for(size_t i = j + 1; i < k1; ++i){
            double x = C[i + j * E];
            for(size_t p = k0; p < j; ++p) x -= L(i, p) * L(j, p);
            L(i, j) = x / ljj;
          }
        }
      }
      if(!bar.wait(stop.failed) || bad.load() != 0) return;
      // the panel's rows below it, four at a time
      tasks(next[2 * s], nb - b1, [&](size_t t){
        const size_t b = b1 + t;
        double *lb = Lrow(b);
        for(size_t j = k0; j < k1; ++j){
          const double ljj = L(j, j);
          for(size_t q = 0; q < 4; ++q){
            const size_t i = 4 * b + q;
            double x = i < E ? C[i + j * E] : 0.0;
            for(size_t p = k0; p < j; ++p) x -= lb[4 * p + q] * L(j, p);
            lb[4 * j + q] = i < E ? x / ljj : 0.0;
          }
        }
      });
      if(!bar.wait(stop.failed)) return;
      // the trailing lower triangle, C_ij -= sum over the panel of L_ip L_jp
      const size_t nrest = nb - b1, ntile = (nrest + CHOL_TILE - 1) / CHOL_TILE;
      tasks(next[2 * s + 1], ntile * (ntile + 1) / 2, [&](size_t t){
        size_t I, J;
        tri_pair(t, I, J);
        double acc[16];
        for(size_t bi = b1 + I * CHOL_TILE; bi < std::min(nb, b1 + (I + 1) * CHOL_TILE); ++bi){
          for(size_t bj = b1 + J * CHOL_TILE; bj <= std::min(bi, b1 + (J + 1) * CHOL_TILE - 1); ++bj){
            for(size_t u = 0; u < 4; ++u){
              for(size_t q = 0; q < 4; ++q){
                const size_t i = 4 * bi + q, j = 4 * bj + u;
                acc[q + 4 * u] = i < E && j < E && i >= j ? C[i + j * E] : 0.0;
              }
            }
            tile4<false>(Lrow(bi) + 4 * k0, Lrow(bj) + 4 * k0, k1 - k0, acc);
            for(size_t u = 0; u < 4; ++u){
              for(size_t q = 0; q < 4; ++q){
                const size_t i = 4 * bi + q, j = 4 * bj + u;
                if(i < E && j < E && i >= j) C[i + j * E] = acc[q + 4 * u];
              }
            }
          }
        }
      });
      if(!bar.wait(stop.failed)) return;
    }

    // W = L^-1, four columns (block c) at a time: rows 4c.. by row block, the earlier rows' terms through tile4, then the block's own
    tasks(next[2 * steps], nb, [&](size_t c){
      double *wc = Wcol(c);
      double acc[16];
      for(size_t b = c; b < nb; ++b){
        for(size_t u = 0; u < 4; ++u){
          for(size_t q = 0; q < 4; ++q) acc[q + 4 * u] = q == u && b == c ? 1.0 : 0.0;
        }
        const double *lb = Lrow(b);
        tile4<false>(lb + 4 * (4 * c), wc, 4 * (b - c), acc);
        double *wb = wc + 4 * (4 * (b - c));
        for(size_t q = 0; q < 4; ++q){
          const size_t i = 4 * b + q;
          for(size_t u = 0; u < 4; ++u){
            double x = acc[q + 4 * u];
            for(size_t p = 0; p < q; ++p) x -= lb[4 * (4 * b + p) + q] * wb[4 * p + u];
            wb[4 * q + u] = i < E ? x / lb[4 * i + q] : 0.0;
          }
        }
      }
    });
    if(!bar.wait(stop.failed)) return;

    // C^-1 = W' W: block (bi, bj), bi >= bj, summed over k >= 4 bi (W is lower: earlier terms are 0), into both triangles of C
    const size_t ntile = (nb + CHOL_TILE - 1) / CHOL_TILE;
    tasks(next[2 * steps + 1], ntile * (ntile + 1) / 2, [&](size_t t){
      size_t I, J;
      tri_pair(t, I, J);
      double acc[16];
      for(size_t bi = I * CHOL_TILE; bi < std::min(nb, (I + 1) * CHOL_TILE); ++bi){
        for(size_t bj = J * CHOL_TILE; bj <= std::min(bi, (J + 1) * CHOL_TILE - 1); ++bj){
          std::fill(acc, acc + 16, 0.0);
          tile4<true>(Wcol(bi), Wcol(bj) + 4 * (4 * (bi - bj)), E4 - 4 * bi, acc);
          for(size_t q = 0; q < 4; ++q){
            for(size_t u = 0; u < 4; ++u){
              const size_t i = 4 * bi + q, j = 4 * bj + u;
              if(i < E && j < E && i >= j){
                C[i + j * E] = acc[q + 4 * u];
                C[j + i * E] = acc[q + 4 * u];
              }
            }
          }
        }
      }
    });
  });
  stop.raise("influence matrix");
  if(bad.load() != 0) return SpdInverse{false, bad.load(), 0.0};

  double ainvnm = 0;
  for(size_t j = 0; j < E; ++j){
    double s = 0;
    for(size_t i = 0; i < E; ++i) s += std::fabs(C[i + j * E]);
    if(!(s <= ainvnm) && !std::isnan(ainvnm)) ainvnm = s;  // NaN stays: rcond 0
  }
  const double rcond = std::isfinite(ainvnm) && ainvnm > 0 && anorm > 0 ? (1 / ainvnm) / anorm : 0.0;

  return SpdInverse{true, 0, rcond};
}

}  // namespace
}  // namespace detail

// C^-1 in place of C (E x E, column-major): C's lower triangle in, the whole of C^-1 out (both triangles), on up to `threads` worker
// threads, the same at any thread count. Not positive definite: positive_definite false (C undefined); rcond < DBL_EPSILON means
// numerically singular, as LAPACK's dpocon. Errors: std::runtime_error, hc::Interrupted (threads.h).
inline SpdInverse spd_inverse(double *C, size_t E, int threads, InterruptFn check){
  return detail::spd_inverse_panel(C, E, threads, check, detail::CHOL_PANEL);
}

}  // namespace hc

#endif
