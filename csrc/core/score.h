// score.h: sender and receiver scores of cell x cell grids, within one ulp of those of HyperCom's original R code
//
// For a ligand l and one receptor subunit r, the original R code builds the cell x cell grid
//   Q[i, j] = (F[i, l] * F[r, j]) / F[i, j]      (F = influence matrix; Q[i, j] = F[i, j] for the network score)
// sets cross-sample entries, the diagonal, zeros and NaN to NA, percent-ranks the remaining K entries together
// ((min rank - 1) / (K - 1)) and averages the ranks over j (sender of i, colMeans) and over i (receiver of j, rowMeans).
//
// Here only the within-sample blocks are visited (every cross-sample entry is NA). Entries are ranked by an
// order-preserving integer image of their value: each entry falls in one of the grid's value buckets in key order, or in one
// of two catch-alls below and above the sampled key range. The bounds come from a sample of the entries: 2^b1 buckets of
// equal width (b1 = 11-14, growing with the grid; up to 15 for a big grid's wide key range; fewer when the sampled key range is
// narrow), or, for a grid above the cache budget scored by several threads, buckets of equal counts from a histogram of the
// sample, so every bucket sorts in L2. Each entry's key bits go to its bucket, then each bucket is sorted in cache as packed (key
// bits, index) words and its entries get their min ranks in place. Any partition in key order gives the same ranks. Each score is
// its exact integer rank sum divided once, sum / (count x (K - 1)), correctly rounded: the same on every computer, and within one
// ulp of the long double means of the original R code. A team of threads scores one grid at a time; several teams run at once when their grids fit the
// cache together, else one team takes all threads and splits the row ranges of a big block among them. Threads run as threads.h
// runs them (errors and interrupts stop the run at the next barrier). Memory per within-sample entry per team: its bucket id (2 B)
// and its key bits, 8 B, or 6 B for a grid above the cache budget on several threads (a bucket then keeps at most 48 key bits; the
// few entries of the catch-alls keep 8 B), plus each thread's sort buffers (16 B per entry of the biggest bucket it ranks).
//
// GridScore (exact) is given every within-sample block of F (from the factored influence matrix, or copied from a dense one) and
// F[cell, ligand] / F[receptor, cell] for the genes of the pairs.
//
// Memory mode (GridScore on Λ): no F block either. Entries are ranked by integer keys ln(a b / F) = A[i] + B'[j] + Λ[i, j] (f2.h),
// Λ = -ln F of the within-sample blocks as 6-byte offsets in tiles of the upper triangle (the host's lambda tiles, about 3 B per entry),
// A, B' the logs of F[cell, ligand] and F[receptor, cell] / D, all made from integers alone; the network grid is ranked by
// ln D[j] - Λ[i, j], the order of F. Only the diagonal is skipped. Scores are within ~1e-11 of the exact kernel's.
//
// Passes (both): a big grid on several threads can place, rank and sum its buckets in P ranges, one
// after the other, recomputing each entry's bucket at each pass instead of storing it: no bucket ids, and a key pool of ~6.75 / P B per
// entry instead of 6 B. Same integer sums, so the same scores at any P.
//
// The stages are in headers included here in order: grid_team.h (limits, knobs, Cells, Buckets, Team, Work), grid_sort.h (ranking a
// bucket), grid_input.h (the entries: Q or keys), grid_buckets.h (sampling, the buckets), grid_place.h (counting, placing, ranking the
// buckets), grid_sums.h (rank sums, scores), grid_passes.h (passes > 1). This file runs a team (run_team) and the teams (run_grids).
// The internals are in hc::detail, with internal linkage: include this header in one translation unit of the host (screen.h and
// influence.h may share it).

#ifndef HYPERCOM_SCORE_H
#define HYPERCOM_SCORE_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "f2.h"
#include "grid_common.h"
#include "grid_args.h"
#include "threads.h"
// The kernel's stages, in the order they build on each other; one translation unit, so that the hot loops inline across them
#include "grid_team.h"
#include "grid_sort.h"
#include "grid_input.h"
#include "grid_buckets.h"
#include "grid_place.h"
#include "grid_sums.h"
#include "grid_passes.h"

namespace hc {
namespace detail {
namespace {


// After each grid: frees per-thread sort buffers above KEEP_SORT_BUFFER entries
void trim_work(Work &w){
  if(w.x.size() > KEEP_SORT_BUFFER){
    std::vector<uint64_t>().swap(w.x);
    std::vector<uint64_t>().swap(w.y);
    std::vector<uint32_t>().swap(w.z);
  }
  if(w.pb.size() > KEEP_SORT_BUFFER) std::vector<uint64_t>().swap(w.pb);
  if(w.sb.size() > KEEP_SORT_BUFFER) std::vector<uint64_t>().swap(w.sb);
  if(w.group.capacity() > KEEP_SORT_BUFFER) std::vector<std::pair<uint64_t, uint64_t>>().swap(w.group);
}

// One team member: score grids until none are left; me = 0 leads
void run_team(const Cells &c, Team &tm, size_t me, const int *lig, const int *rec, size_t G, std::atomic<size_t> &next,
              const std::atomic<bool> &failed, double *snd, double *rcv){
  const size_t n = c.out.size(), nchunks = tm.chunks.size();
  Work w(c, tm);
  for(;;){
    tm.bar.sync(failed);
    if(me == 0){
      tm.g = failed.load() ? G : next.fetch_add(1);
      if(tm.g < G){
        tm.lig = lig[tm.g];
        tm.rec = rec[tm.g];
      }
      tm.next_count = 0;
      tm.next_split = 0;
      tm.next_place = 0;
      tm.next_bucket = 0;
      tm.next_sum = 0;
    }
    tm.bar.sync(failed);
    const size_t g = tm.g;
    if(g >= G) break;
    prepare_ab(c, tm, me);
    tm.bar.sync(failed);
    sample_keys(c, tm, me);
    tm.bar.sync(failed);
    uint64_t lo, hi;
    int range;
    const bool sampled = key_range(tm, lo, hi, range);
    const int tc = range > TABLE_BITS ? range - TABLE_BITS : 0;  // big grids: histogram cells of 2^tc keys from lo
    const size_t ncell = (size_t) ((hi - lo) >> tc) + 1;
    if(tm.big && sampled){
      sample_cells(c, tm, me, lo, tc, ncell);
      tm.bar.sync(failed);
    }
    if(me == 0) make_buckets(tm, c.cap, sampled, lo, range, tc, ncell);
    tm.bar.sync(failed);
    const Buckets &bk = tm.bk;
    const size_t NB = bk.nb + 2;
    if(w.start.size() < NB + 1){
      w.start.resize(NB + 1);
      w.at.resize(NB);
      w.rp.resize(NB);
    }
    w.start[0] = 0;
    if(tm.slabbed){
      if(tm.next_count.fetch_add(1) == 0) fill_slabs(c, tm, bk, w);
      tm.bar.sync(failed);
      for(size_t d = 0; d < NB; ++d) w.start[d + 1] = w.start[d] + tm.full[d] * SLAB + tm.slab_pos[d] % SLAB;
    } else {
      for(size_t ch; (ch = tm.next_count.fetch_add(1)) < nchunks; ){
        if(bk.map) count_chunk<true>(c, tm, bk, ch, w);
        else count_chunk<false>(c, tm, bk, ch, w);
      }
      tm.bar.sync(failed);
      split_buckets(tm, NB);
      tm.bar.sync(failed);
      for(size_t d = 0; d < NB; ++d) w.start[d + 1] = w.start[d] + tm.tot[d];
      if(tm.multi){
        run_passes(c, tm, me, bk, w, failed, snd + g * n, rcv + g * n);
        trim_work(w);
        continue;
      }
      if(tm.big){
        if(me == 0) six_storage(tm, bk, 0, NB);
        tm.bar.sync(failed);
      }
      for(size_t ch; (ch = tm.next_place.fetch_add(1)) < nchunks; ){
        if(!tm.big) place_chunk_ids(c, tm, bk, ch, w);
        else if(bk.map) place_chunk_six_nt<true>(c, tm, bk, ch, w);
        else place_chunk_six_nt<false>(c, tm, bk, ch, w);
      }
      tm.bar.sync(failed);
    }
    rank_buckets(tm, bk, w, 0, NB);
    tm.bar.sync(failed);
    const double denom = (double) w.start[NB] - 1.0;
    for(size_t ch; (ch = tm.next_sum.fetch_add(1)) < nchunks; ){
      if(tm.slabbed) sum_chunk<Store::SLABS>(c, tm, bk, ch, denom, w, snd + g * n, rcv + g * n);
      else sum_chunk<Store::RUNS>(c, tm, bk, ch, denom, w, snd + g * n, rcv + g * n);
    }
    if(tm.has_split){
      tm.bar.sync(failed);
      finish_columns(c, tm, me, denom, rcv + g * n);
      if(tm.has_rsplit) finish_rows(c, tm, me, denom, snd + g * n);
    }
    trim_work(w);
  }
}


// The cells grouped into the within-sample blocks of grid_common.h (out: the cell at each position). The rank sums must fit uint64
// (RANK_SUM_MAX) and the ranks, counts and their products stay exact as doubles (GRID_MAX).
void group_cells(Cells &c, const int *sample, size_t n){
  c.block_start.push_back(0);
  for(const std::vector<int> &members : sample_blocks(sample, n)){
    for(int k : members) c.out.push_back(k);
    const size_t size = members.size();
    c.block_off.push_back(c.cap);
    c.block_start.push_back(c.out.size());
    c.cap += size * size;
    c.max_block = std::max(c.max_block, size);
  }
  if(c.cap >= GRID_MAX){
    throw std::invalid_argument("grid scoring: too many cells (the sum of squared sample sizes must stay below 2^52); split the cells "
                                "into more samples");
  }
  if((double) c.max_block * (double) c.cap >= RANK_SUM_MAX){
    throw std::invalid_argument("grid scoring: a sample is too big (its cells times the sum of squared sample sizes must stay below 9.2e18); "
                                "split it into smaller samples");
  }
}

// Sender and receiver scores (cell x pair, column-major, zero-filled by the host) of the grids of ligands lp and receptor subunits rp
// (negative: the network score); a big grid on several threads in `passes` ranges of buckets when passes > 1
void run_grids(const Cells &c, const int *lp, const int *rp, size_t G, int threads, size_t passes, double *snd, double *rcv,
               hc::InterruptFn check){
  const size_t cores = std::thread::hardware_concurrency();
  size_t nt = G == 0 || threads < 1 ? 1 : threads;
  if(cores > 0) nt = std::min(nt, cores);
  const size_t bytes = std::max<size_t>(1, grid_bytes(c));
  const size_t fit = std::max<size_t>(1, CACHE_BUDGET / bytes);
  const size_t nteams = std::max<size_t>(1, std::min(std::min(nt, fit), G));
  std::vector<std::unique_ptr<Team>> teams;
  std::vector<std::pair<Team *, size_t>> member;  // each thread's team and place in it
  try {
    for(size_t k = 0; k < nteams; ++k){
      teams.push_back(std::make_unique<Team>(c, nt / nteams + (k < nt % nteams ? 1 : 0), nt == 1, passes));
      for(size_t me = 0; me < teams[k]->size; ++me) member.emplace_back(teams[k].get(), me);
    }
  } catch(std::bad_alloc &){
    throw hc::OutOfMemory("grid scoring: not enough memory for the grid buffers (" + std::to_string(nteams * bytes >> 20) +
                          " MB); use fewer threads or close other programs");
  }

  const unsigned mxcsr = get_mxcsr();
  std::atomic<size_t> next(0);
  hc::Stop stop(check);
  hc::run_threads(member.size(), stop, [&](size_t k){
    set_mxcsr(mxcsr);
    run_team(c, *member[k].first, member[k].second, lp, rp, G, next, stop.failed, snd, rcv);
  });
  stop.raise("grid scoring");
}

}  // namespace
}  // namespace detail
namespace {

// The sender and receiver scores of the grids. The constructor checks the arguments (std::invalid_argument) and groups the cells;
// run fills the host's cells x grids matrices
class GridScore {
 public:
  // The exact kernel on the within-sample blocks of F (nblocks doubles). passes > 1 ranks a big grid on several threads in that many
  // ranges of buckets (the multi-pass path memory mode takes; the same scores at any passes)
  GridScore(const GridArgs &x, const double *blocks, size_t nblocks, int passes) : lig(x.lig), rec(x.rec), G(x.G), npasses((size_t) passes) {
    check_args(x, passes);
    block_cells(x);
    if(nblocks != c.cap) throw std::invalid_argument("grid scoring: blocks do not match the samples; make them again for these cells");
    c.Fb = blocks;
  }

  // Memory mode: ranking by the keys A + B' + Λ (f2.h). bytes, base, toff: Λ for the same cells and samples at p fractional bits
  // (base: int64 bits in doubles); D: the adjacency's row sums of the cells, in the order of sample; A and B every entry positive and
  // finite
  GridScore(const GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
            const double *D, size_t nD, int p, int passes) : lig(x.lig), rec(x.rec), G(x.G), npasses((size_t) passes) {
    check_args(x, passes);
    const size_t n = x.n;
    block_cells(x);
    const size_t nblocks = c.block_start.size() - 1;
    std::vector<size_t> sizes(nblocks);
    for(size_t blk = 0; blk < nblocks; ++blk) sizes[blk] = c.block_start[blk + 1] - c.block_start[blk];
    detail::check_lambda(nbytes, nbase, toff, ntoff, D, nD, x.A, x.A_rows * x.A_cols, x.B, x.B_rows * x.B_cols, sizes, n, p, "grid scoring");
    c.LamT = bytes;
    c.lbase.resize(nblocks);
    if(nblocks > 0) std::memcpy(c.lbase.data(), base, nblocks * sizeof(int64_t));  // int64 bits in doubles
    c.toff.resize(nblocks);
    for(size_t blk = 0; blk < nblocks; ++blk) c.toff[blk] = (size_t) toff[blk];
    c.p = p;
    c.lD52.resize(n);
    c.kD.resize(n);
    for(size_t k = 0; k < n; ++k){
      c.lD52[k] = f2::fixlog52(D[c.out[k]]);
      c.kD[k] = f2::round_shift(c.lD52[k], 52 - p);
    }
  }

  // Rows of the results: the cells, in the order of sample
  size_t cells() const {
    return c.out.size();
  }

  // sender and receiver: cells() x G each, column-major, zero-filled; check: the host's interrupt check
  void run(int threads, double *sender, double *receiver, InterruptFn check) const {
    detail::run_grids(c, lig, rec, G, threads, npasses, sender, receiver, check);
  }

 private:
  detail::Cells c;
  const int *lig, *rec;
  size_t G, npasses;

  // One row of A and one column of B per cell, one receptor per ligand (both negative for the network grid), passes at least 1,
  // sample ids positive
  static void check_args(const GridArgs &x, int passes){
    if(x.A_rows != x.n || x.B_cols != x.n) throw std::invalid_argument("grid scoring: A needs one row and B one column per cell");
    if(x.G_rec != x.G) throw std::invalid_argument("grid scoring: lig and rec must have the same length (one receptor per ligand)");
    if(passes < 1) throw std::invalid_argument("grid scoring: passes must be at least 1");
    detail::check_samples(x.sample, x.n, "grid scoring");
    for(size_t g = 0; g < x.G; ++g){
      if((int64_t) x.lig[g] >= (int64_t) x.A_cols || (int64_t) x.rec[g] >= (int64_t) x.B_rows || (x.lig[g] < 0) != (x.rec[g] < 0)){
        throw std::invalid_argument("grid scoring: a ligand or receptor index is out of range (lig: 0-based columns of A, rec: 0-based rows "
                                    "of B, both negative for the network grid)");
      }
    }
  }

  // The cells of the grids by position (A's rows, B's columns) in the blocks of their samples, each block given whole (in Fb, or as
  // Λ's tiles)
  void block_cells(const GridArgs &x){
    c.A = x.A;
    c.B = x.B;
    c.nrec = x.B_rows;
    detail::group_cells(c, x.sample, x.n);
  }
};

}  // namespace

// The kernel constants hosts' memory estimates and batch sizes use: cache_budget (bytes of team buffers in flight at once),
// grid_entry_bytes (team buffer bytes per within-sample entry), pass_slack_div and pass_slack_max (passes > 1: a pass's key pool holds
// cap / passes entries plus cap / (passes x pass_slack_div), at most pass_slack_max, 6 B each), key_bits (memory mode: fractional bits
// of the keys at which the host makes Λ)
struct KernelConstants {
  double cache_budget, grid_entry_bytes, pass_slack_div, pass_slack_max;
  int key_bits;
};

inline KernelConstants kernel_constants(){
  return {(double) detail::CACHE_BUDGET, (double) detail::GRID_ENTRY_BYTES, (double) detail::PASS_SLACK_DIV,
          (double) detail::PASS_SLACK_MAX, f2::KEY_BITS};
}

}  // namespace hc

#endif
