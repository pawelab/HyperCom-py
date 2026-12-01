// influence.h: the woodbury influence matrix from its factors, without LAPACK (the host inverts the hyperedge matrix C with its own)
//
// The adjacency of a hypergraph is A = H H' with its diagonal set to 0, H the node x hyperedge incidence counts. So K = D - (1 - r) A =
// Delta - (1 - r) H H' with the diagonal Delta = D + (1 - r) diag(H H'), and by the Woodbury identity K^-1 = Delta^-1 + (1 - r) Y C^-1 Y'
// with Y = Delta^-1 H and the hyperedge x hyperedge matrix C = I - (1 - r) H' Y, symmetric positive definite. Since M = D^-1 K, F =
// r K^-1 D = r Delta^-1 D + r (1 - r) Y Z with Z = C^-1 Y' D (e x n). Every entry of Y, C^-1 and Z is >= 0, so each entry of F is a sum
// of nonnegative terms (no cancellation). F is never stored: the factors (H, Delta, Z) take O(e n) memory, and any block F[rows, cols]
// is made from them on demand at |rows| x |cols| x (hyperedges per row node), each entry the same at any `threads` and in any block.
//
// Steps (the host's: inputs, results, and C^-1 by LAPACK dpotrf + dpocon + dpotri on the lower triangle of C):
//   woodbury_delta   Delta from the row sums D, checked against the hyperedges
//   woodbury_c       C's lower triangle (the host inverts it in place), mirror_lower its upper triangle
//   woodbury_z       Z = C^-1 Y' D
//   fill_block       F[rows, cols]; influence_blocks: the grid kernels' within-sample blocks (dense_blocks: from a dense F)
//   influence_lambda memory mode's Λ = -ln F tiles of 6-byte integer keys (f2.h), a panel at a time, no F block held
// Threads: fill_block, C and Z split their columns among worker threads (threads.h), each entry made by one thread in a fixed order, so
// the results do not depend on the thread count. Errors: std::invalid_argument, std::runtime_error, hc::Interrupted.
//
// No contraction of a * b + c into one fused multiply-add: an FMA rounds once instead of twice, so F would differ in the last bits
// between CPUs that have one (arm64) and those whose default build does not use it (x86-64). Clang honours the standard pragma; GCC
// ignores it in C++ and contracts on arm64 (its default -ffp-contract=fast), so there F can differ in the last bits; MSVC does not
// contract by default.
//
// Internal linkage: include this header in one translation unit of the host (score.h and screen.h may share it).
#ifndef HYPERCOM_INFLUENCE_H
#define HYPERCOM_INFLUENCE_H

#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "f2.h"
#include "grid_common.h"
#include "threads.h"

namespace hc {
namespace {

const size_t BLOCK_COLS = 32;           // fill_block: columns per task
const size_t Z_COLS = 64;               // woodbury_z: columns of Z per task
const double ROWSUM_TOL = 1e-12;        // woodbury_delta: relative tolerance of adj's row sums against the hyperedges
const size_t PANEL = 256;               // influence_lambda: columns per panel, a multiple of f2::TILE (a panel's rows end on a tile's
                                        // edge)
const int64_t MARGIN = (int64_t) 1 << 20;  // influence_lambda: Λ's base lies this far below the smallest libm estimate, far more than
                                        // libm's logs and fixlog52 can differ (a few units at 2^-44)
static_assert(PANEL % f2::TILE == 0, "a panel's rows end on a tile's edge");

// The error for H's slots that are not a compressed-column matrix
const char *const H_FORM = "H must be a node x hyperedge sparse matrix in compressed-column form (R's dgCMatrix, scipy's csc_matrix)";

// printf-style message
template <class... Args> std::string format(const char *fmt, Args... args){
  char buf[512];
  std::snprintf(buf, sizeof buf, fmt, args...);
  return buf;
}

// fn(worker, task) for tasks 0..ntasks-1, each once, on up to nthreads worker threads (worker 0..nthreads-1) while the calling thread
// polls for an interrupt (threads.h); with one worker the tasks run on the calling thread, which polls between them. An error or an
// interrupt stops the workers at their next task and is thrown here.
template <class Fn> void run_tasks(int nthreads, size_t ntasks, Fn fn, InterruptFn check){
  Stop stop(check);
  const size_t nt = std::min<size_t>(std::max(1, nthreads), ntasks);
  if(nt <= 1){
    Poll poll(check);
    for(size_t t = 0; t < ntasks; ++t){
      if(poll()){
        stop.interrupt();
        break;
      }
      fn(0, t);
    }
  } else {
    std::atomic<size_t> next(0);
    run_threads(nt, stop, [&](size_t worker){
      for(size_t t; !stop.failed.load(std::memory_order_relaxed) && (t = next.fetch_add(1)) < ntasks; ) fn((int) worker, t);
    });
  }
  stop.raise("influence matrix");
}

// The incidence by node (hyperedges ascending, with their counts) from the slots of a node x hyperedge CSC matrix of positive counts
// (R's dgCMatrix, scipy's csc_matrix: hp E + 1 column pointers, hi row indices, hx counts), and the size (summed counts) of each
// hyperedge
struct Incidence {
  size_t N, E;
  std::vector<size_t> nptr;
  std::vector<int> nedge;
  std::vector<double> nh, edge_size;
};

inline Incidence node_incidence(const int *hp, size_t np, const int *hi, size_t nhi, const double *hx, size_t nhx, int n){
  if(n < 1) throw std::invalid_argument("the hypergraph needs at least one node");
  if(np < 2 || hp[0] != 0 || (size_t) hp[np - 1] != nhi || nhi != nhx) throw std::invalid_argument(H_FORM);
  Incidence h;
  h.N = n;
  h.E = np - 1;
  const size_t NNZ = nhi;
  for(size_t e = 0; e < h.E; ++e){
    if(hp[e + 1] < hp[e]) throw std::invalid_argument(H_FORM);
  }
  for(size_t k = 0; k < NNZ; ++k){
    if(hi[k] < 0 || hi[k] >= n || !(hx[k] > 0) || !std::isfinite(hx[k])) throw std::invalid_argument("H must hold positive, finite counts in the rows of its nodes");
  }

  h.nptr.assign(h.N + 1, 0);
  for(size_t k = 0; k < NNZ; ++k) ++h.nptr[hi[k] + 1];
  for(size_t i = 0; i < h.N; ++i) h.nptr[i + 1] += h.nptr[i];
  h.nedge.resize(NNZ);
  h.nh.resize(NNZ);
  h.edge_size.assign(h.E, 0);
  std::vector<size_t> fill(h.nptr.begin(), h.nptr.end() - 1);
  for(size_t e = 0; e < h.E; ++e){
    for(int k = hp[e]; k < hp[e + 1]; ++k){
      h.nedge[fill[hi[k]]] = (int) e;
      h.nh[fill[hi[k]]++] = hx[k];
      h.edge_size[e] += hx[k];
    }
  }

  return h;
}

// Y = H / Delta by node, in the order of the node incidence
inline std::vector<double> scaled_incidence(const Incidence &h, const double *delta){
  std::vector<double> ny(h.nedge.size());
  for(size_t i = 0; i < h.N; ++i){
    for(size_t k = h.nptr[i]; k < h.nptr[i + 1]; ++k) ny[k] = h.nh[k] / delta[i];
  }

  return ny;
}

// The factors' sizes: one row sum and one Delta per node, Z (Z_rows x Z_cols) one row per hyperedge and one column per node
inline void check_factors(const Incidence &h, size_t nrs, size_t ndelta, size_t Z_rows, size_t Z_cols){
  if(nrs != h.N || ndelta != h.N) throw std::invalid_argument("the factors need one row sum and one Delta per node");
  if(Z_rows != h.E || Z_cols != h.N) throw std::invalid_argument("Z must have one row per hyperedge and one column per node");
}

inline void check_nodes(const int *idx, size_t n, size_t N){
  for(size_t k = 0; k < n; ++k){
    if(idx[k] < 0 || (size_t) idx[k] >= N) throw std::invalid_argument("a node index is out of range (0-based, below the number of nodes)");
  }
}

// The within-sample blocks of the grid kernels' layout (grid_common.h), each the nodes of its cells: cell holds each cell's 0-based
// node, sample its sample (from 1); what: the error's prefix
inline std::vector<std::vector<int>> cell_blocks(const int *cell, size_t ncell, const int *sample, size_t nsample, size_t N, const char *what){
  check_nodes(cell, ncell, N);
  if(nsample != ncell) throw std::invalid_argument(std::string(what) + ": sample needs one id per cell");
  detail::check_samples(sample, nsample, what);
  std::vector<std::vector<int>> blocks = detail::sample_blocks(sample, nsample);
  for(std::vector<int> &m : blocks){
    for(int &k : m) k = cell[k];
  }

  return blocks;
}

inline size_t blocks_total(const std::vector<std::vector<int>> &blocks){
  size_t total = 0;
  for(const std::vector<int> &m : blocks) total += m.size() * m.size();
  return total;
}

// F[rows, cols] into out (column-major, leading dimension ld) from the factors: r (1 - r) times the sum over the row node's
// hyperedges, ascending, of Y * Z, plus r rs / Delta on the diagonal. Columns go in blocks of BLOCK_COLS, with Z of the block
// laid out hyperedge-major; each entry is made by one thread in a fixed order, so F is the same at any thread count.
inline void fill_block(const Incidence &h, const std::vector<double> &ny, const double *Z, const double *rs, const double *delta, double r,
                       const int *rows, size_t nr, const int *cols, size_t nc, double *out, size_t ld, int threads, InterruptFn check){
  const size_t E = h.E, nblocks = (nc + BLOCK_COLS - 1) / BLOCK_COLS;
  if(nr == 0 || nblocks == 0) return;
  const int nt = std::max(1, std::min<int>(threads, (int) nblocks));
  std::vector<std::vector<double>> zt(nt, std::vector<double>(E * BLOCK_COLS));
  const double c = 1 - r, rc = r * c;
  run_tasks(nt, nblocks, [&](int w, size_t b){
    double *z = zt[w].data();
    const size_t c0 = b * BLOCK_COLS, nb = std::min(BLOCK_COLS, nc - c0);
    std::fill(z, z + E * BLOCK_COLS, 0.0);
    for(size_t jj = 0; jj < nb; ++jj){
      const double *zc = Z + (size_t) cols[c0 + jj] * E;
      for(size_t e = 0; e < E; ++e) z[e * BLOCK_COLS + jj] = zc[e];
    }
    for(size_t ii = 0; ii < nr; ++ii){
      const size_t i = rows[ii];
      double acc[BLOCK_COLS] = {0};
      for(size_t k = h.nptr[i]; k < h.nptr[i + 1]; ++k){
        const double y = ny[k];
        const double *ze = z + (size_t) h.nedge[k] * BLOCK_COLS;
        for(size_t jj = 0; jj < BLOCK_COLS; ++jj) acc[jj] += y * ze[jj];
      }
      for(size_t jj = 0; jj < nb; ++jj){
        const size_t j = cols[c0 + jj];
        double f = rc * acc[jj];
        if(i == j) f += r * rs[j] / delta[j];
        out[ii + (c0 + jj) * ld] = f;
      }
    }
  }, check);
}

// Delta = D + (1 - r) diag(H H') with D (rs, the adjacency's row sums) checked against the hyperedges
inline std::vector<double> woodbury_delta(const Incidence &h, const double *rs, size_t nrs, double r){
  if(nrs != h.N) throw std::invalid_argument("influence matrix: one row sum per node");
  const double c = 1 - r;
  std::vector<double> delta(h.N);
  for(size_t i = 0; i < h.N; ++i){
    double d = 0, sq = 0;
    for(size_t k = h.nptr[i]; k < h.nptr[i + 1]; ++k){
      d += h.nh[k] * (h.edge_size[h.nedge[k]] - h.nh[k]);
      sq += h.nh[k] * h.nh[k];
    }
    if(!(rs[i] > 0) || !std::isfinite(rs[i])) throw std::invalid_argument("method \"woodbury\" needs a positive row sum for every node of adj");
    if(std::fabs(d - rs[i]) > ROWSUM_TOL * rs[i]){
      throw std::invalid_argument(format("hyperedges do not match adj: node %d has row sum %g in adj and %g from the hyperedges", (int) i + 1,
                                         rs[i], d));
    }
    delta[i] = rs[i] + c * sq;
  }

  return delta;
}

// C = I - (1 - r) H' Y: its lower triangle by column into C (E x E, column-major, zero-filled by the host); hp, hi, hx: the slots of H
inline void woodbury_c(const Incidence &h, const int *hp, const int *hi, const double *hx, const double *delta, double r, int threads,
                       double *C, InterruptFn check){
  const size_t E = h.E;
  const double c = 1 - r;
  run_tasks(threads, E, [&](int, size_t f){
    double *col = C + f * E;
    for(int k = hp[f]; k < hp[f + 1]; ++k){
      const size_t i = hi[k];
      const double yf = hx[k] / delta[i];
      const int *first = h.nedge.data() + h.nptr[i], *last = h.nedge.data() + h.nptr[i + 1];
      for(const int *q = std::lower_bound(first, last, (int) f); q < last; ++q) col[*q] += h.nh[q - h.nedge.data()] * yf;
    }
    for(size_t e = f; e < E; ++e) col[e] = (e == f ? 1.0 : 0.0) - c * col[e];
  }, check);
}

// The upper triangle of an E x E column-major matrix from its lower one
inline void mirror_lower(double *C, size_t E){
  for(size_t f = 0; f < E; ++f){
    for(size_t e = f + 1; e < E; ++e) C[f + e * E] = C[e + f * E];
  }
}

// Z = C^-1 Y' D (E x N, column-major, zero-filled by the host), column j summed over the node's hyperedges in ascending order; Cinv
// whole (mirrored)
inline void woodbury_z(const Incidence &h, const std::vector<double> &ny, const double *Cinv, const double *rs, int threads, double *Z,
                       InterruptFn check){
  const size_t N = h.N, E = h.E;
  run_tasks(threads, (N + Z_COLS - 1) / Z_COLS, [&](int, size_t b){
    for(size_t j = b * Z_COLS; j < std::min(N, b * Z_COLS + Z_COLS); ++j){
      double *zc = Z + j * E;
      for(size_t k = h.nptr[j]; k < h.nptr[j + 1]; ++k){
        const double wj = ny[k] * rs[j];
        const double *cf = Cinv + (size_t) h.nedge[k] * E;
        for(size_t e = 0; e < E; ++e) zc[e] += cf[e] * wj;
      }
    }
  }, check);
}

// The within-sample blocks of F from the factors, each column-major, one after the other, into out (blocks_total(blocks) doubles)
inline void influence_blocks(const Incidence &h, const std::vector<double> &ny, const double *Z, const double *rs, const double *delta,
                             double r, const std::vector<std::vector<int>> &blocks, int threads, double *out, InterruptFn check){
  size_t off = 0;
  for(const std::vector<int> &m : blocks){
    fill_block(h, ny, Z, rs, delta, r, m.data(), m.size(), m.data(), m.size(), out + off, m.size(), threads, check);
    off += m.size() * m.size();
  }
}

// The within-sample blocks copied from a dense N x N F (column-major), without a temporary
inline void dense_blocks(const double *F, size_t N, const std::vector<std::vector<int>> &blocks, double *out){
  for(const std::vector<int> &m : blocks){
    for(int j : m){
      const double *col = F + (size_t) j * N;
      for(int i : m) *out++ = col[i];
    }
  }
}

// Memory mode: the fractional bits of Λ's keys
inline void check_key_bits(int p){
  if(p < 0 || p > f2::KEY_BITS_MAX) throw std::invalid_argument("memory mode: p must be from 0 to 48 (the default is 44)");
}

// Memory mode, the layout of Λ's tiles: each block's byte offset (toff, doubles as R keeps them) and the bytes of all (the host
// allocates total + f2::SLACK, zeroed)
inline size_t lambda_layout(const std::vector<std::vector<int>> &blocks, double *toff){
  size_t total = 0;
  for(size_t b = 0; b < blocks.size(); ++b){
    const size_t T = (blocks[b].size() + f2::TILE - 1) / f2::TILE;
    toff[b] = (double) total;
    total += f2::TILE_BYTES * (T * (T + 1) / 2);
  }
  return total;
}

// Memory mode: Λ of the within-sample blocks straight from the factors, no F block held. Λ[i, j] = -round((ln(F[i, j] / D[j]) +
// ln(F[j, i] / D[i])) / 2 at 2^p), the logs by f2::fixlog52 (integers only, so the same bits on every computer), stored as 6-byte
// offsets from a per-block base in the tiles of f2.h: the upper triangle (F is symmetric up to rounding, so Λ is made symmetric by the
// average), diagonal tiles whole (their lower half too, read as stored), the diagonal and padding 0 (bytes zero-filled by the host).
// toff from lambda_layout; base: each block's int64 base, its bits in a double. A panel of PANEL columns at a time: F[cells, panel] and
// F[panel, cells] by fill_block. Each block is made twice: the offsets need the block's base before the first is written, and keeping
// F until then would take the 8 bytes per entry memory mode avoids. The first pass estimates each block's smallest Λ with libm logs and
// takes MARGIN below it as the base; the second makes the exact keys and writes them. Throws if a block's span does not fit 48 bits.
inline void influence_lambda(const Incidence &h, const std::vector<double> &ny, const double *Z, const double *rs, const double *delta,
                             double r, const std::vector<std::vector<int>> &blocks, int p, int threads, char *bytes, const double *toff,
                             double *base, InterruptFn check){
  const size_t nblocks = blocks.size(), TL = f2::TILE;
  const int nt = std::max(1, threads), sh = 52 - p;
  const double sc = std::ldexp(1.0, p);
  std::atomic<bool> wide(false), bad(false);
  for(size_t b = 0; b < nblocks; ++b){
    const std::vector<int> &m = blocks[b];
    const size_t s = m.size();
    base[b] = 0;
    if(s < 2) continue;
    std::vector<double> Dn(s);
    for(size_t k = 0; k < s; ++k) Dn[k] = rs[m[k]];
    char *o = bytes + (size_t) toff[b];
    std::vector<double> A, C;
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for(int pass = 0; pass < 2; ++pass){
      const int64_t bs = lo;
      for(size_t j0 = 0; j0 < s; j0 += PANEL){
        const size_t w = std::min(PANEL, s - j0), nrow = j0 + w;
        A.resize(nrow * w);
        C.resize(w * nrow);
        fill_block(h, ny, Z, rs, delta, r, m.data(), nrow, m.data() + j0, w, A.data(), nrow, nt, check);
        fill_block(h, ny, Z, rs, delta, r, m.data() + j0, w, m.data(), nrow, C.data(), w, nt, check);
        std::vector<int64_t> tlo(w, INT64_MAX), thi(w, INT64_MIN);
        run_tasks(nt, w, [&](int, size_t jl){
          const size_t j = j0 + jl, i1 = std::min(s, (j | (TL - 1)) + 1);  // rows to the end of j's diagonal tile
          const double *a = A.data() + jl * nrow;
          for(size_t i = 0; i < i1; ++i){
            if(i == j) continue;
            const double fij = a[i] / Dn[j], fji = C[jl + i * w] / Dn[i];
            if(pass == 0){
              if(!(fij > 0) || !(fji > 0) || !std::isfinite(fij) || !std::isfinite(fji)){
                bad.store(true);
                continue;
              }
              const int64_t v = (int64_t) std::llround(-0.5 * (std::log(fij) + std::log(fji)) * sc);
              tlo[jl] = std::min(tlo[jl], v);
              thi[jl] = std::max(thi[jl], v);
              continue;
            }
            const int64_t lam = -f2::round_shift(f2::fixlog52(fij) + f2::fixlog52(fji), sh + 1), d = lam - bs;
            if(d < 0 || (d >> 48)) wide.store(true);
            f2::put48(o + f2::tile_offset(i, j), (uint64_t) d);
          }
        }, check);
        if(pass == 0){
          for(size_t jl = 0; jl < w; ++jl){
            lo = std::min(lo, tlo[jl]);
            hi = std::max(hi, thi[jl]);
          }
        }
      }
      if(pass == 0){
        if(bad.load()){
          throw std::invalid_argument("memory mode: cells of one sample are not connected in the hypergraph (influence 0); use the exact "
                                      "kernels (give more memory)");
        }
        if(lo > hi) lo = hi = 0;
        lo -= MARGIN;
        if((uint64_t) (hi + MARGIN - lo) >> 48){
          throw std::invalid_argument("memory mode: the influence values of a sample span too wide a range; use the exact kernels (give "
                                      "more memory)");
        }
      }
    }
    std::memcpy(&base[b], &lo, sizeof lo);
  }
  if(wide.load()){
    throw std::runtime_error("internal error: a memory-mode value left the range set for its sample; please report at "
                             "https://github.com/pawelab/HyperCom/issues");
  }
}

}  // namespace
}  // namespace hc

#endif
