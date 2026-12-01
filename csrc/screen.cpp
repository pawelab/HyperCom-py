// screen.cpp: the shared core's screening kernel (core/screen.h) for the Python module, the bucket ids kept across calls, and R's
// screening bucket table for the GPU backend
#include <algorithm>
#include <mutex>
#include <vector>
#include "core/screen.h"
#include "kernels.h"

namespace {

hc::ScreenIds kept_ids;                 // bucket ids kept across calls (keep), freed by screen_release
std::mutex kept_mutex;                  // held for a whole keep run and by screen_release (they run without the GIL)

}  // namespace

void screen_blocks(const hc::GridArgs &x, const double *blocks, size_t nblocks, int threads, double id_budget, bool keep, double *out[4],
                   hc::InterruptFn check){
  const hc::GridScreen gs(x, blocks, nblocks);
  std::unique_lock<std::mutex> lock(kept_mutex, std::defer_lock);
  if(keep) lock.lock();
  gs.run(threads, id_budget, keep ? &kept_ids : nullptr, out[0], out[1], out[2], out[3], check);
}

void screen_lambda(const hc::GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
                   const double *D, size_t nD, int p, int threads, double id_budget, bool keep, double *out[4], hc::InterruptFn check){
  const hc::GridScreen gs(x, bytes, nbytes, base, nbase, toff, ntoff, D, nD, p);
  std::unique_lock<std::mutex> lock(kept_mutex, std::defer_lock);
  if(keep) lock.lock();
  gs.run(threads, id_budget, keep ? &kept_ids : nullptr, out[0], out[1], out[2], out[3], check);
}

void screen_release(){
  const std::lock_guard<std::mutex> lock(kept_mutex);
  kept_ids.release();
}

size_t coarse_cells(){
  return (size_t) 1 << hc::detail::COARSE_BITS;
}

// As a screening team member makes it (core/screen.h run_member): the range of the sampled keys (0: not sampled), their histogram over
// the coarse cells, the sub-buckets of each cell
BucketTable make_buckets(const uint64_t *keys, size_t n, uint64_t *cell_base, uint64_t *cell_shift){
  uint64_t lo = ~(uint64_t) 0, hi = 0;
  for(size_t k = 0; k < n; ++k){
    if(keys[k] == 0) continue;
    lo = std::min(lo, keys[k]);
    hi = std::max(hi, keys[k]);
  }
  hc::detail::ScreenBuckets bk;
  hc::detail::set_range(bk, lo, hi);
  std::vector<uint64_t> h(bk.ncoarse, 0);
  for(size_t k = 0; k < n; ++k){
    if(keys[k] != 0) ++h[(keys[k] - bk.lo) >> bk.cshift];
  }
  hc::detail::set_cells(bk, h.data());
  for(size_t c = 0; c < bk.ncoarse; ++c){
    cell_base[c] = bk.cell[c].base;
    cell_shift[c] = bk.cell[c].shift;
  }

  return {bk.lo, bk.mask, bk.cshift, (uint64_t) bk.ncoarse, (uint64_t) bk.nb};
}
