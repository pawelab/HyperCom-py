// kernels.h: the shared core's kernels for the Python module, each from its own translation unit (score.cpp, screen.cpp: the core's
// score.h and screen.h are never in one). Plain pointers, column-major as R holds them; outputs allocated by the caller (numpy). They
// throw as the core does; check is the interrupt check.
#ifndef HYPERCOM_PY_KERNELS_H
#define HYPERCOM_PY_KERNELS_H

#include <cstddef>
#include <cstdint>
#include "core/grid_args.h"
#include "core/threads.h"

// Exact scores: sender and receiver n x G, column-major, zero-filled
void score_blocks(const hc::GridArgs &x, const double *blocks, size_t nblocks, int passes, int threads, double *sender, double *receiver,
                  hc::InterruptFn check);

// Memory mode: Λ (bytes, base as int64 bits in doubles, toff, D), p fractional bits
void score_lambda(const hc::GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
                  const double *D, size_t nD, int p, int passes, int threads, double *sender, double *receiver, hc::InterruptFn check);

// Bounds: out = sender_lo, sender_hi, receiver_lo, receiver_hi, n x G each, column-major; keep: the module's kept bucket ids
void screen_blocks(const hc::GridArgs &x, const double *blocks, size_t nblocks, int threads, double id_budget, bool keep, double *out[4],
                   hc::InterruptFn check);
void screen_lambda(const hc::GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
                   const double *D, size_t nD, int p, int threads, double id_budget, bool keep, double *out[4], hc::InterruptFn check);
void screen_release();

// The screening bucket table from sampled keys (R's, for the GPU backend): coarse cells' first bucket and shift into cell_base and
// cell_shift (2^12 each); returns lo, cshift, mask, ncoarse, nb
struct BucketTable {
  uint64_t lo, mask;
  int cshift;
  uint64_t ncoarse, nb;
};
BucketTable make_buckets(const uint64_t *keys, size_t n, uint64_t *cell_base, uint64_t *cell_shift);
size_t coarse_cells();

// fixlog52 of each x (positive finite doubles)
void fixlog52(const double *x, size_t n, int64_t *out);

// influence.cpp: the woodbury steps (core/influence.h). H: the slots of the node x hyperedge CSC incidence
struct HSlots {
  const int *hp, *hi;
  const double *hx;
  size_t np, nnz, N;
};
// Delta (N) from the row sums, and C's lower triangle into C (E x E, column-major, zero-filled)
void woodbury_delta_c(const HSlots &H, const double *rs, size_t nrs, double r, int threads, double *delta, double *C, hc::InterruptFn check);
// C^-1 in place of C's lower triangle (E x E column-major; core/chol.h): whether C is positive definite, its failing column (1-based),
// the reciprocal condition number
bool spd_inverse(double *C, size_t E, int threads, size_t &column, double &rcond, hc::InterruptFn check);
// Z = C^-1 Y' D into Z (E x N column-major, zero-filled); Cinv whole
void woodbury_z(const HSlots &H, const double *delta, const double *Cinv, const double *rs, int threads, double *Z, hc::InterruptFn check);
// F[rows, cols] into out (column-major, nr x nc)
void influence_block(const HSlots &H, const double *rs, const double *delta, const double *Z, double r, const int *rows, size_t nr,
                     const int *cols, size_t nc, int threads, double *out, hc::InterruptFn check);
// Memory mode: the samples' blocks (sample_blocks_count), Λ's byte offsets (toff) and bytes (returned; the caller allocates
// bytes + memory_mode.SLACK, zeroed), then Λ's tiles and bases
size_t sample_blocks_count(const int *sample, size_t n);
size_t lambda_layout(const int *cell, size_t ncell, const int *sample, size_t N, double *toff, size_t ntoff);
void influence_lambda(const HSlots &H, const double *rs, const double *delta, const double *Z, double r, const int *cell, size_t ncell,
                      const int *sample, int p, int threads, char *bytes, const double *toff, double *base, hc::InterruptFn check);

// The kernel constants (core/score.h)
void kernel_constants(double &cache_budget, double &grid_entry_bytes, double &pass_slack_div, double &pass_slack_max, int &key_bits);

#endif
