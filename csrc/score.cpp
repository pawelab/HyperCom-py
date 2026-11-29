// score.cpp: the shared core's scoring kernel (core/score.h) for the Python module; also fixlog52 and the kernel constants
#include "core/score.h"
#include "kernels.h"

void score_blocks(const hc::GridArgs &x, const double *blocks, size_t nblocks, int passes, int threads, double *sender, double *receiver,
                  hc::InterruptFn check){
  const hc::GridScore gs(x, blocks, nblocks, passes);
  gs.run(threads, sender, receiver, check);
}

void score_lambda(const hc::GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
                  const double *D, size_t nD, int p, int passes, int threads, double *sender, double *receiver, hc::InterruptFn check){
  const hc::GridScore gs(x, bytes, nbytes, base, nbase, toff, ntoff, D, nD, p, passes);
  gs.run(threads, sender, receiver, check);
}

void fixlog52(const double *x, size_t n, int64_t *out){
  for(size_t k = 0; k < n; ++k) out[k] = f2::fixlog52(x[k]);
}

void kernel_constants(double &cache_budget, double &grid_entry_bytes, double &pass_slack_div, double &pass_slack_max, int &key_bits){
  const hc::KernelConstants k = hc::kernel_constants();
  cache_budget = k.cache_budget;
  grid_entry_bytes = k.grid_entry_bytes;
  pass_slack_div = k.pass_slack_div;
  pass_slack_max = k.pass_slack_max;
  key_bits = k.key_bits;
}
