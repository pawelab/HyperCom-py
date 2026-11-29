// grid_args.h: what both grid kernels (GridScore in score.h, GridScreen in screen.h) read, column-major as R holds it
#ifndef HYPERCOM_GRID_ARGS_H
#define HYPERCOM_GRID_ARGS_H

#include <cstddef>

namespace hc {

// A = F[cells, ligand genes] (A_rows = n x A_cols), B = F[receptor genes, cells] (B_rows x B_cols = n), a sample id >= 1 per cell, and
// per grid the column of A and the row of B (0-based; both negative for the network grid, scoring only); G_rec: the length of rec,
// checked against G
struct GridArgs {
  const double *A;
  size_t A_rows, A_cols;
  const double *B;
  size_t B_rows, B_cols;
  const int *sample;
  size_t n;
  const int *lig, *rec;
  size_t G, G_rec;
};

}  // namespace hc

#endif
