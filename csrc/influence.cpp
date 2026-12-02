// influence.cpp: the shared core's woodbury influence steps (core/influence.h) for the Python module. H is given as the slots of its
// node x hyperedge CSC matrix (hp E + 1 column pointers, hi node indices, hx counts), as R's dgCMatrix holds it; Z column-major E x N
// (the port's Zt, N x E C-order, is the same memory). The inverse of C is the core's too (core/chol.h): R's to the bit.
#include "core/influence.h"
#include "core/chol.h"
#include "kernels.h"

namespace {

hc::Incidence incidence(const HSlots &H){
  return hc::node_incidence(H.hp, H.np, H.hi, H.nnz, H.hx, H.nnz, (int) H.N);
}

}  // namespace

void woodbury_delta_c(const HSlots &H, const double *rs, size_t nrs, double r, int threads, double *delta, double *C, hc::InterruptFn check){
  const hc::Incidence h = incidence(H);
  const std::vector<double> d = hc::woodbury_delta(h, rs, nrs, r);
  std::copy(d.begin(), d.end(), delta);
  hc::woodbury_c(h, H.hp, H.hi, H.hx, delta, r, threads, C, check);
}

bool spd_inverse(double *C, size_t E, int threads, size_t &column, double &rcond, hc::InterruptFn check){
  const hc::SpdInverse res = hc::spd_inverse(C, E, threads, check);
  column = res.column;
  rcond = res.rcond;
  return res.positive_definite;
}

void woodbury_z(const HSlots &H, const double *delta, const double *Cinv, const double *rs, int threads, double *Z, hc::InterruptFn check){
  const hc::Incidence h = incidence(H);
  const std::vector<double> ny = hc::scaled_incidence(h, delta);
  hc::woodbury_z(h, ny, Cinv, rs, threads, Z, check);
}

void influence_block(const HSlots &H, const double *rs, const double *delta, const double *Z, double r, const int *rows, size_t nr,
                     const int *cols, size_t nc, int threads, double *out, hc::InterruptFn check){
  const hc::Incidence h = incidence(H);
  hc::check_nodes(rows, nr, h.N);
  hc::check_nodes(cols, nc, h.N);
  const std::vector<double> ny = hc::scaled_incidence(h, delta);
  hc::fill_block(h, ny, Z, rs, delta, r, rows, nr, cols, nc, out, nr, threads, check);
}

size_t lambda_layout(const int *cell, size_t ncell, const int *sample, size_t N, double *toff, size_t ntoff){
  const std::vector<std::vector<int>> blocks = hc::cell_blocks(cell, ncell, sample, ncell, N, "memory mode");
  if(ntoff != blocks.size()) throw std::invalid_argument("memory mode: toff needs one entry per sample");
  return hc::lambda_layout(blocks, toff);
}

size_t sample_blocks_count(const int *sample, size_t n){
  return hc::detail::sample_blocks(sample, n).size();
}

void influence_lambda(const HSlots &H, const double *rs, const double *delta, const double *Z, double r, const int *cell, size_t ncell,
                      const int *sample, int p, int threads, char *bytes, const double *toff, double *base, hc::InterruptFn check){
  const hc::Incidence h = incidence(H);
  const std::vector<std::vector<int>> blocks = hc::cell_blocks(cell, ncell, sample, ncell, h.N, "memory mode");
  hc::check_key_bits(p);
  const std::vector<double> ny = hc::scaled_incidence(h, delta);
  hc::influence_lambda(h, ny, Z, rs, delta, r, blocks, p, threads, bytes, toff, base, check);
}
