// screen.h: bounds of the sender and receiver scores of cell x cell grids without ranking them, for the background pairs of
// the p-values of prioritization
//
// For each grid this gives every cell a lower and an upper bound of the sender and receiver scores that score.h returns. Each
// entry Q = (a * b) / F of a within-sample block (the kernel's expression, so the same doubles, and the same skipped entries) is placed
// in a value bucket of its order-preserving key. With S_d the number of entries in the buckets below bucket d, an entry of bucket d has
// min rank - 1 in [S_d, S_{d+1} - 1] whatever the order inside the bucket. A score is the mean of its entries' (min rank - 1) / (K - 1),
// so the sums of these integer bounds over the same entries (exact in uint64), divided as the kernel divides, bound it up to the
// rounding of the divisions (~1e-16 relative; the hosts widen the bounds by 1e-12). Any partition of the keys into ordered buckets
// gives valid bounds; the buckets only set how tight they are.
//
// Buckets: from a sample of the entries (every SAMPLE_STEP-th entry of each block, at least SAMPLE_MIN entries in all, at most about
// 2^SCREEN_SAMPLE_BITS), the sampled key range is cut into 2^COARSE_BITS coarse cells, and each cell into the power of two of
// equal-width sub-buckets nearest above its sampled share of NB_TARGET buckets; at most IDS_MAX buckets, so their ids fit uint16,
// and keys outside the sampled range go to two catch-alls.
// Locating a key reads one 8-byte coarse entry. Two passes per grid: the first counts the entries of each bucket and keeps each
// entry's bucket id (2 B), the second adds the bounds of the ids in position order. Teams of threads screen grids from one queue, one
// grid per team at a time; the members of a team share its ids and split its columns, with per-member counts and row sums merged
// (integers: the bounds do not depend on the threads or teams). Teams are as small as the ids of all teams at once fit id_budget
// bytes: one thread each for small grids, all threads in one team for big ones. Memory: 2 B per within-sample entry per team, beside
// the 8 B of the blocks, and 24 B per cell per thread for the row sums. The ids can be kept from one call to the next (a ScreenIds the host
// owns): made once, never zero-filled (the count pass writes every id before the sum pass reads it), freed by ScreenIds::release: new
// memory is slow to first touch, so batches of a big data set screen faster with kept ids. The threads run as threads.h runs them (a
// thread that cannot start, an error or an interrupt ends the run; the barriers let the others go). Worker threads take the calling
// thread's SSE control word, as in score.h.
//
// Memory mode (GridScreen on Λ): the same buckets, passes and teams on the integer keys of f2.h, A[i] + B'[j] + Λ[i, j], read from
// Λ's tiles instead of F, so the bounds hold for the memory-mode scores as the exact ones do for the exact scores. The keys are
// integers made from integers, so they do not depend on the threads either. Only the diagonal is skipped (a and b are positive and
// finite, so no key stands for 0 or NaN). The count pass reads each stored tile once and makes the keys of (i, j) and (j, i) from it
// (count_tiles); the ids are kept tile-major. Memory: Λ's ~3 B per entry instead of the blocks' 8, so the hosts give an id budget of 2 B per
// entry, one team for all threads, one id buffer (whole tiles: about 1 + 14 / s times 2 B per entry for a block of s cells).
//
// The internals are in hc::detail, with internal linkage: include this header in one translation unit of the host (score.h and
// influence.h may share it).
#ifndef HYPERCOM_SCREEN_H
#define HYPERCOM_SCREEN_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "f2.h"
#include "grid_args.h"
#include "grid_common.h"
#include "screen_ids.h"
#include "threads.h"

namespace hc {
namespace detail {
namespace {


// Tuning knobs: speed and tightness only, never a result
const size_t NB_TARGET = 32768;         // buckets aimed at (about 2x after rounding to powers of two, at most IDS_MAX)
const int COARSE_BITS = 12;             // coarse cells of the sampled key range
const size_t SAMPLE_MIN = (size_t) 1 << 16;  // bucket bounds from every SAMPLE_STEP-th entry of a block, or more often, so that a grid
                                        // gives at least this many,
const int SCREEN_SAMPLE_BITS = 20;      // or less often, every (entries >> 20)-th (odd), when that is sparser: big grids sample faster
const size_t CHUNK = 256;               // rows of Q made at once
const size_t COLS = 8;                  // columns per unit of work

// The blocks: cells of each, offsets, and units of work (COLS columns of one block). Memory mode keeps the ids tile-major (count_tiles):
// a block's at toffid, 64 per tile of 8 x 8, tiles_total in all
struct Layout {
  std::vector<std::vector<int>> members;
  std::vector<uint64_t> size_of;        // the block size of each cell
  std::vector<size_t> off, toffid;
  size_t total = 0, tiles_total = 0;
  struct Unit {
    size_t blk, j0, j1;
  };
  std::vector<Unit> units;
};

Layout make_layout(const int *sample, size_t n){
  Layout lay;
  lay.members = sample_blocks(sample, n);
  lay.size_of.assign(n, 0);
  for(const auto &m : lay.members){
    for(int k : m) lay.size_of[k] = m.size();
  }
  for(size_t blk = 0; blk < lay.members.size(); ++blk){
    const size_t s = lay.members[blk].size();
    const size_t nT = (s + f2::TILE - 1) / f2::TILE;
    lay.off.push_back(lay.total);
    lay.total += s * s;
    lay.toffid.push_back(lay.tiles_total);
    lay.tiles_total += f2::TILE * f2::TILE * nT * nT;
    for(size_t j0 = 0; j0 < s; j0 += COLS) lay.units.push_back({blk, j0, std::min(s, j0 + COLS)});
  }
  return lay;
}

// a and b of each block, contiguous; in memory mode also their keys (gather_share)
struct GridData {
  std::vector<std::vector<double>> a, b;
  std::vector<std::vector<int64_t>> ka, kb;
};

// GridData's buffers for the blocks (ka, kb: memory mode)
void size_grid_data(const Layout &lay, bool keys, GridData &gd){
  const size_t nblocks = lay.members.size();
  gd.a.resize(nblocks);
  gd.b.resize(nblocks);
  gd.ka.resize(keys ? nblocks : 0);
  gd.kb.resize(keys ? nblocks : 0);
  for(size_t blk = 0; blk < nblocks; ++blk){
    const size_t s = lay.members[blk].size();
    gd.a[blk].resize(s);
    gd.b[blk].resize(s);
    if(keys){
      gd.ka[blk].resize(s);
      gd.kb[blk].resize(s);
    }
  }
}

struct Coarse {
  uint32_t base;                        // first bucket of the cell
  uint32_t shift;                       // sub-bucket = (key offset within the cell) >> shift
};

struct ScreenBuckets {
  uint64_t lo = 0, mask = 0;
  int cshift = 0;
  size_t ncoarse = 0, nb = 0;           // buckets 1..nb; 0 below the sampled range, nb + 1 above
  std::vector<Coarse> cell;
  inline size_t locate(uint64_t k) const {
    return (size_t) hc::bucket_of(k, lo, cshift, mask, ncoarse, nb, [this](hc::u64 c, hc::u64 &base, hc::u64 &shift){
      base = cell[c].base;
      shift = cell[c].shift;
    });
  }
};

// The coarse cells of the sampled key range [lo, hi]; none if nothing was sampled (every entry then goes to catch-all 1)
void set_range(ScreenBuckets &bk, uint64_t lo, uint64_t hi){
  bk.nb = 0;
  bk.ncoarse = 0;
  bk.lo = 0;
  bk.cshift = 0;
  bk.mask = 0;
  if(lo > hi) return;
  const int R = bit_width(hi - lo);
  bk.lo = lo;
  bk.cshift = R > COARSE_BITS ? R - COARSE_BITS : 0;
  bk.mask = bk.cshift ? (((uint64_t) 1 << bk.cshift) - 1) : 0;
  bk.ncoarse = (size_t) ((hi - lo) >> bk.cshift) + 1;
}

// Sub-buckets of each coarse cell from its sampled count h[c]: the smallest power of two 2^t with 2^t * total >= h[c] * target, in
// integers (every team member builds its own table, so the tables must not depend on a thread's floating-point mode), the counts
// scaled down to fit 64 bits (target <= 2^15, so t <= 15); halve the target until at most IDS_MAX buckets (target 1 gives one bucket
// per coarse cell)
void set_cells(ScreenBuckets &bk, const uint64_t *h){
  uint64_t total = 0;
  for(size_t c = 0; c < bk.ncoarse; ++c) total += h[c];
  bk.cell.resize(bk.ncoarse);
  if(bk.ncoarse == 0) return;
  const int scale = std::max(0, bit_width(total) + 17 - 64);
  const uint64_t tot = total >> scale;
  for(uint64_t target = NB_TARGET; ; target /= 2){
    size_t next = 1;
    for(size_t c = 0; c < bk.ncoarse; ++c){
      const uint64_t want = (h[c] >> scale) * target;
      int t = 0;
      while(t < bk.cshift && (tot << t) < want) ++t;
      bk.cell[c].base = (uint32_t) next;
      bk.cell[c].shift = (uint32_t) (bk.cshift - t);
      next += (size_t) 1 << t;
    }
    bk.nb = next - 1;
    if(bk.nb <= IDS_MAX || target <= 1) break;
  }
}

// First pass over a unit: entries per bucket and the id of each entry
template <class Count> void count_unit(const Layout &lay, const double *F, const GridData &gd, const ScreenBuckets &bk, const Layout::Unit &u,
                                       Count *cnt, uint16_t *ids){
  const size_t s = lay.members[u.blk].size(), off = lay.off[u.blk];
  const double *Fb = F + off, *a = gd.a[u.blk].data(), *b = gd.b[u.blk].data();
  double q[CHUNK];
  for(size_t jj = u.j0; jj < u.j1; ++jj){
    const double *f = Fb + jj * s;
    uint16_t *id = ids + off + jj * s;
    for(size_t i0 = 0; i0 < s; i0 += CHUNK){
      const size_t m = std::min(CHUNK, s - i0);
      make_q(a + i0, b[jj], f + i0, m, q);
      const size_t diag = jj - i0;     // wraps above m when the diagonal is not in these rows
      for(size_t k = 0; k < m; ++k){
        uint64_t v;
        std::memcpy(&v, q + k, sizeof v);
        if(zero_or_nan(v) || k == diag){
          id[i0 + k] = SKIP;
          continue;
        }
        const size_t d = bk.locate(flip_key(v));
        ++cnt[d];
        id[i0 + k] = (uint16_t) d;
      }
    }
  }
}

// Second pass over a unit: the bounds of each entry's rank added to its row and column (written as receiver bounds, out by cell, lo
// then hi). Two integer adds per entry and side: the high sum gets S_{d+1}, the - 1 per entry is taken off once per counted entry at
// the end, and a third sum counts the skipped entries (rare: the diagonal), so the counts come from the block size. A row's three
// sums sit together, rows[3 i .. 3 i + 2] (low, high, skipped): one cache line per entry, where three arrays of n each start on a
// page boundary and alias
template <class Count> void sum_unit(const Layout &lay, const Layout::Unit &u, const Count *st, const uint16_t *ids, double denom, uint64_t *rows,
                                     double *rlo, double *rhi){
  const std::vector<int> &mem = lay.members[u.blk];
  const size_t s = mem.size(), off = lay.off[u.blk];
  for(size_t jj = u.j0; jj < u.j1; ++jj){
    const uint16_t *id = ids + off + jj * s;
    uint64_t cl = 0, ch = 0, skip = 0;
    for(size_t ii = 0; ii < s; ++ii){
      const uint16_t d = id[ii];
      uint64_t *r = rows + 3 * (size_t) mem[ii];
      if(d == SKIP){
        ++r[2];
        ++skip;
        continue;
      }
      const uint64_t l = st[d], h = st[d + 1];
      r[0] += l;
      r[1] += h;
      cl += l;
      ch += h;
    }
    const uint64_t cn = s - skip;
    rlo[mem[jj]] = (double) cl / ((double) cn * denom);
    rhi[mem[jj]] = (double) (ch - cn) / ((double) cn * denom);
  }
}

struct Input {
  const double *F, *A, *B;
  const int *lig, *rec;
  size_t nA, nB, n, G;
  // Memory mode: Λ's tiles (f2.h) instead of F, which is then unused
  const char *lam = nullptr;
  std::vector<int64_t> base{};          // per block: Λ's base
  std::vector<size_t> toff{};           // per block: byte offset of its tiles
  std::vector<std::vector<int64_t>> lD{};  // per block: fixlog52(D) of its cells
  int sh = 0;                           // 52 - p: the keys' rounding shift
};

// Bucket ids a team holds: one per entry, memory mode tile-major (whole tiles of 64)
inline size_t id_count(const Layout &lay, const Input &in){
  return in.lam ? lay.tiles_total : lay.total;
}

// Member me of k: a and b of grid g for its share of the positions (blocks in order, the cells of a block in order), and in memory mode
// their keys, as score.h makes them: ka = fix(ln a), kb = fix(ln b - ln D) + Λ's base. Every member gathers its share (two logs
// per cell in memory mode)
void gather_share(const Layout &lay, const Input &in, size_t g, GridData &gd, size_t me, size_t k){
  const size_t p0 = in.n * me / k, p1 = in.n * (me + 1) / k;
  const double *A = in.A + (size_t) in.lig[g] * in.nA, *B = in.B + (size_t) in.rec[g];
  size_t first = 0;
  for(size_t blk = 0; blk < lay.members.size() && first < p1; ++blk){
    const std::vector<int> &m = lay.members[blk];
    const size_t s = m.size(), q0 = std::max(p0, first) - first, q1 = std::min(p1, first + s) - first;
    for(size_t q = q0; q < q1; ++q){
      const double a = A[m[q]], b = B[(size_t) m[q] * in.nB];
      gd.a[blk][q] = a;
      gd.b[blk][q] = b;
      if(in.lam){
        gd.ka[blk][q] = f2::round_shift(f2::fixlog52(a), in.sh);
        gd.kb[blk][q] = f2::round_shift(f2::fixlog52(b) - in.lD[blk][q], in.sh) + in.base[blk];
      }
    }
    first += s;
  }
}

// fn(key) for the sampled entries of a unit (every step-th entry of its block, counted from the block's first), those not skipped:
// Q's order-preserving key, or in memory mode the entry's integer key (only the diagonal skipped)
template <class Fn> void sample_unit(const Layout &lay, const Input &in, const GridData &gd, const Layout::Unit &u, size_t step, Fn fn){
  const size_t s = lay.members[u.blk].size();
  auto each = [&](auto key){
    for(size_t q = (u.j0 * s + step - 1) / step * step; q < u.j1 * s; q += step) key(q / s, q % s, q);
  };
  if(in.lam){
    const int64_t *ka = gd.ka[u.blk].data(), *kb = gd.kb[u.blk].data();
    const char *T = in.lam + in.toff[u.blk];
    each([&](size_t jj, size_t ii, size_t){
      if(ii != jj) fn((uint64_t) (ka[ii] + kb[jj] + f2::tile_value(T, ii, jj)) ^ SIGN);
    });
    return;
  }
  const double *Fb = in.F + lay.off[u.blk], *a = gd.a[u.blk].data(), *b = gd.b[u.blk].data();
  each([&](size_t jj, size_t ii, size_t q){
    const double v = (a[ii] * b[jj]) / Fb[q];
    if(!skipped(ii, jj, v)) fn(sortable_key(v));
  });
}

// Memory mode: count_unit on the keys, each stored Λ tile read once, in storage order. Unit J (one column of tiles) takes tiles (I, J),
// I <= J, contiguous in the block's tiles; an entry gives the key of (i, j) and, off the diagonal tiles, of (j, i) (Λ is symmetric):
// each Λ entry is decoded once for both, and no tile is read transposed. Ids are tile-major (tile (I, J) at toffid + 64 (J nT + I),
// entry (r, c) of the tile at 8 c + r), so the mirrored ids fill whole 128-byte tiles of unit I's part. Counts and ids do not depend
// on the order of the units (run_member takes them last first: the units of high J hold the most tiles).
template <class Count> void count_tiles(const Layout &lay, const Input &in, const GridData &gd, const ScreenBuckets &bk, const Layout::Unit &u,
                                        Count *cnt, uint16_t *ids){
  static_assert(COLS == f2::TILE, "a unit of work is one column of tiles");
  const size_t TL = f2::TILE, s = lay.members[u.blk].size(), nT = (s + TL - 1) / TL, J = u.j0 / TL, c1 = u.j1 - u.j0;
  const int64_t *ka = gd.ka[u.blk].data(), *kb = gd.kb[u.blk].data();
  const char *T = in.lam + in.toff[u.blk];
  uint16_t *base = ids + lay.toffid[u.blk];
  for(size_t I = 0; I <= J; ++I){
    const char *t = T + f2::TILE_BYTES * (J * (J + 1) / 2 + I);
    const size_t r1 = std::min(TL, s - TL * I);
    uint16_t *idt = base + TL * TL * (J * nT + I), *idm = base + TL * TL * (I * nT + J);
    for(size_t c = 0; c < c1; ++c){
      const size_t j = TL * J + c;
      for(size_t r = 0; r < r1; ++r){
        const size_t i = TL * I + r;
        const int64_t v = (int64_t) f2::get48(t + 6 * (TL * c + r));
        if(i == j){
          idt[TL * c + r] = SKIP;
          continue;
        }
        const size_t d = bk.locate((uint64_t) (ka[i] + kb[j] + v) ^ SIGN);
        ++cnt[d];
        idt[TL * c + r] = (uint16_t) d;
        if(I < J){
          const size_t d2 = bk.locate((uint64_t) (ka[j] + kb[i] + v) ^ SIGN);
          ++cnt[d2];
          idm[TL * r + c] = (uint16_t) d2;
        }
      }
    }
  }
}

// Memory mode: sum_unit on the tile-major ids; the same integer sums, so the same bounds
template <class Count> void sum_tiles(const Layout &lay, const Layout::Unit &u, const Count *st, const uint16_t *ids, double denom, uint64_t *rows,
                                      double *rlo, double *rhi){
  const std::vector<int> &mem = lay.members[u.blk];
  const size_t TL = f2::TILE, s = mem.size(), nT = (s + TL - 1) / TL, J = u.j0 / TL, c1 = u.j1 - u.j0;
  const uint16_t *base = ids + lay.toffid[u.blk];
  uint64_t cl[f2::TILE] = {0}, ch[f2::TILE] = {0}, skip[f2::TILE] = {0};
  for(size_t I = 0; I < nT; ++I){
    const uint16_t *idt = base + TL * TL * (J * nT + I);
    const size_t r1 = std::min(TL, s - TL * I);
    for(size_t c = 0; c < c1; ++c){
      for(size_t r = 0; r < r1; ++r){
        const uint16_t d = idt[TL * c + r];
        uint64_t *rw = rows + 3 * (size_t) mem[TL * I + r];
        if(d == SKIP){
          ++rw[2];
          ++skip[c];
          continue;
        }
        const uint64_t l = st[d], h = st[d + 1];
        rw[0] += l;
        rw[1] += h;
        cl[c] += l;
        ch[c] += h;
      }
    }
  }
  for(size_t c = 0; c < c1; ++c){
    const size_t jj = TL * J + c;
    const uint64_t cn = s - skip[c];
    rlo[mem[jj]] = (double) cl[c] / ((double) cn * denom);
    rhi[mem[jj]] = (double) (ch[c] - cn) / ((double) cn * denom);
  }
}

struct Output {
  double *slo, *shi, *rlo, *rhi;
};

// A team of threads that screens one grid at a time: grids from a shared queue, units of columns shared out among the members,
// counts and row sums per member, merged. Every member works out the buckets itself from the members' samples (no wait for one
// member). Every buffer is made before the threads start (the members gather each grid's a and b into buffers already sized, and
// each member's bucket table has room for every coarse cell), so no team thread allocates.
template <class Count> struct ScreenTeam {
  size_t size = 0;
  std::vector<uint16_t> own;            // the ids when not kept
  uint16_t *ids = nullptr;
  std::vector<std::vector<Count>> cnt;
  std::vector<Count> start;
  std::vector<std::vector<uint64_t>> rows, hist, h;     // rows: each member's row sums, 3 per cell (sum_unit)
  std::vector<ScreenBuckets> bk;
  std::vector<uint64_t> lo, hi;
  GridData gd;
  std::atomic<size_t> unit[4];
  hc::Barrier bar;
  size_t g = 0;
  double denom = 0;

  ScreenTeam(const Layout &lay, const Input &in, size_t members, size_t t, hc::ScreenIds *kept) : size(members),
    cnt(members, std::vector<Count>(IDS_MAX + 2, 0)), start(IDS_MAX + 3, 0), rows(members, std::vector<uint64_t>(3 * in.n, 0)),
    hist(members, std::vector<uint64_t>((size_t) 1 << COARSE_BITS, 0)),
    h(members, std::vector<uint64_t>((size_t) 1 << COARSE_BITS, 0)), bk(members), lo(members), hi(members), bar(members) {
    for(auto &x : bk) x.cell.reserve((size_t) 1 << COARSE_BITS);
    const size_t nids = id_count(lay, in);
    if(kept){
      ids = kept->get(t, nids);
    } else {
      own.resize(nids);
      ids = own.data();
    }
    size_grid_data(lay, in.lam != nullptr, gd);
    for(auto &u : unit) u.store(0);
  }
};

// Member me of team tm: screen grids until the queue is empty
template <class Count> void run_member(const Layout &lay, const Input &in, const Output &out, size_t step, ScreenTeam<Count> &tm, size_t me,
                                       std::atomic<size_t> &next, const std::atomic<bool> &failed){
  const size_t n = in.n, U = lay.units.size(), k = tm.size;
  ScreenBuckets &bk = tm.bk[me];
  std::vector<uint64_t> &h = tm.h[me];
  for(;;){
    if(me == 0){
      tm.g = next.fetch_add(1);
      for(auto &u : tm.unit) u.store(0);
    }
    if(!tm.bar.wait(failed)) return;
    const size_t g = tm.g;
    if(g >= in.G) break;
    gather_share(lay, in, g, tm.gd, me, k);
    if(!tm.bar.wait(failed)) return;

    uint64_t lo = ~(uint64_t) 0, hi = 0;
    auto range = [&](uint64_t key){ lo = std::min(lo, key); hi = std::max(hi, key); };
    for(size_t x = tm.unit[0].fetch_add(1); x < U; x = tm.unit[0].fetch_add(1)){
      sample_unit(lay, in, tm.gd, lay.units[x], step, range);
    }
    tm.lo[me] = lo;
    tm.hi[me] = hi;
    if(!tm.bar.wait(failed)) return;
    set_range(bk, *std::min_element(tm.lo.begin(), tm.lo.end()), *std::max_element(tm.hi.begin(), tm.hi.end()));
    uint64_t *hm = tm.hist[me].data();
    std::fill(hm, hm + ((size_t) 1 << COARSE_BITS), 0);
    auto tally = [&](uint64_t key){ ++hm[(key - bk.lo) >> bk.cshift]; };
    for(size_t x = tm.unit[1].fetch_add(1); x < U; x = tm.unit[1].fetch_add(1)){
      sample_unit(lay, in, tm.gd, lay.units[x], step, tally);
    }
    if(!tm.bar.wait(failed)) return;
    for(size_t c = 0; c < bk.ncoarse; ++c){
      h[c] = 0;
      for(size_t t = 0; t < k; ++t) h[c] += tm.hist[t][c];
    }
    set_cells(bk, h.data());

    Count *cm = tm.cnt[me].data();
    for(size_t x = tm.unit[2].fetch_add(1); x < U; x = tm.unit[2].fetch_add(1)){
      if(in.lam) count_tiles(lay, in, tm.gd, bk, lay.units[U - 1 - x], cm, tm.ids);
      else count_unit(lay, in.F, tm.gd, bk, lay.units[x], cm, tm.ids);
    }
    if(!tm.bar.wait(failed)) return;
    const size_t nd = bk.nb + 2;
    for(size_t d = nd * me / k; d < nd * (me + 1) / k; ++d){
      Count c = 0;
      for(size_t t = 0; t < k; ++t){
        c += tm.cnt[t][d];
        tm.cnt[t][d] = 0;
      }
      tm.start[d + 1] = c;
    }
    if(!tm.bar.wait(failed)) return;
    if(me == 0){
      tm.start[0] = 0;
      for(size_t d = 1; d < nd + 1; ++d) tm.start[d] += tm.start[d - 1];
      tm.denom = (double) tm.start[nd] - 1.0;
    }
    if(!tm.bar.wait(failed)) return;
    for(size_t x = tm.unit[3].fetch_add(1); x < U; x = tm.unit[3].fetch_add(1)){
      if(in.lam) sum_tiles(lay, lay.units[x], tm.start.data(), tm.ids, tm.denom, tm.rows[me].data(), out.rlo + g * n, out.rhi + g * n);
      else sum_unit(lay, lay.units[x], tm.start.data(), tm.ids, tm.denom, tm.rows[me].data(), out.rlo + g * n, out.rhi + g * n);
    }
    if(!tm.bar.wait(failed)) return;
    for(size_t i = n * me / k; i < n * (me + 1) / k; ++i){
      uint64_t l = 0, hh = 0, c = 0;
      for(size_t t = 0; t < k; ++t){
        uint64_t *r = tm.rows[t].data() + 3 * i;
        l += r[0];
        hh += r[1];
        c += r[2];
        r[0] = r[1] = r[2] = 0;
      }
      c = lay.size_of[i] - c;
      hh -= c;
      out.slo[g * n + i] = (double) l / ((double) c * tm.denom);
      out.shi[g * n + i] = (double) hh / ((double) c * tm.denom);
    }
    if(!tm.bar.wait(failed)) return;
  }
}

// Teams of about k threads (sizes differing by at most one), at most one per grid, all screening grids from one queue
template <class Count> void screen_teams(const Layout &lay, const Input &in, const Output &out, size_t nt, size_t k, size_t step,
                                          hc::ScreenIds *kept, hc::InterruptFn check){
  const size_t nteams = std::max<size_t>(1, std::min(nt / k, in.G));
  std::vector<std::unique_ptr<ScreenTeam<Count>>> teams;
  std::vector<std::pair<size_t, size_t>> member;  // each thread's team and place in it
  try {
    for(size_t t = 0; t < nteams; ++t){
      teams.push_back(std::make_unique<ScreenTeam<Count>>(lay, in, nt / nteams + (t < nt % nteams), t, kept));
      for(size_t me = 0; me < teams[t]->size; ++me) member.emplace_back(t, me);
    }
  } catch(const std::bad_alloc &){
    throw hc::OutOfMemory("grid screening: not enough memory (" + std::to_string(id_count(lay, in) * sizeof(uint16_t) >> 20) +
                          " MB per team of threads); use fewer threads or close other programs");
  }
  std::atomic<size_t> next(0);
  hc::Stop stop(check);
  const unsigned mxcsr = get_mxcsr();
  hc::run_threads(member.size(), stop, [&](size_t w){
    set_mxcsr(mxcsr);
    run_member(lay, in, out, step, *teams[member[w].first], member[w].second, next, stop.failed);
  });
  stop.raise("grid screening");
}

}  // namespace
}  // namespace detail
namespace {

// The bounds of the sender and receiver scores of the grids. The constructor checks the arguments (std::invalid_argument) and lays
// out the blocks; run fills the host's four cells x grids matrices
class GridScreen {
 public:
  // Exact: the within-sample blocks of F (nblocks doubles)
  GridScreen(const GridArgs &x, const double *blocks, size_t nblocks) : lay(checked_layout(x)),
    in{blocks, x.A, x.B, x.lig, x.rec, x.A_rows, x.B_rows, x.A_rows, x.G} {
    if(nblocks != lay.total) throw std::invalid_argument("grid screening: blocks do not match the samples; make them again for these cells");
    check_rank_sums();
  }

  // Memory mode: the keys of f2.h, from Λ's tiles (bytes, base, toff made at p fractional bits; base: int64 bits in doubles), D the
  // adjacency's row sums of the cells in the order of sample; A and B positive and finite. Bounds of the memory-mode scores
  GridScreen(const GridArgs &x, const char *bytes, size_t nbytes, const double *base, size_t nbase, const double *toff, size_t ntoff,
             const double *D, size_t nD, int p) : lay(checked_layout(x)),
    in{nullptr, x.A, x.B, x.lig, x.rec, x.A_rows, x.B_rows, x.A_rows, x.G} {
    const size_t nblocks = lay.members.size();
    std::vector<size_t> sizes(nblocks);
    for(size_t blk = 0; blk < nblocks; ++blk) sizes[blk] = lay.members[blk].size();
    detail::check_lambda(nbytes, nbase, toff, ntoff, D, nD, x.A, x.A_rows * x.A_cols, x.B, x.B_rows * x.B_cols, sizes, x.A_rows, p,
                 "grid screening");
    in.lam = bytes;
    in.sh = 52 - p;
    in.base.resize(nblocks);
    if(nblocks > 0) std::memcpy(in.base.data(), base, nblocks * sizeof(int64_t));  // int64 bits in doubles
    in.toff.resize(nblocks);
    in.lD.resize(nblocks);
    for(size_t blk = 0; blk < nblocks; ++blk){
      const std::vector<int> &m = lay.members[blk];
      in.toff[blk] = (size_t) toff[blk];
      in.lD[blk].resize(m.size());
      for(size_t k = 0; k < m.size(); ++k) in.lD[blk][k] = f2::fixlog52(D[m[k]]);
    }
    check_rank_sums();
  }

  // Rows of the results: the cells, in the order of sample
  size_t cells() const {
    return in.n;
  }

  // sender_lo, sender_hi, receiver_lo, receiver_hi: cells() x G each, column-major (every entry written); threads: at most the
  // hardware's; teams of threads as small as their bucket ids fit id_budget bytes together (0: one team per thread); kept: the ids
  // kept across calls, or nullptr; check: the host's interrupt check
  void run(int threads, double id_budget, ScreenIds *kept, double *slo, double *shi, double *rlo, double *rhi, InterruptFn check) const {
    if(in.G == 0 || in.n == 0) return;
    const detail::Output out = {slo, shi, rlo, rhi};
    const size_t step = std::max(std::max<size_t>(1, std::min<size_t>(detail::SAMPLE_STEP, lay.total / detail::SAMPLE_MIN)),
                                 (lay.total >> detail::SCREEN_SAMPLE_BITS) | 1);
    const size_t cores = std::thread::hardware_concurrency();
    size_t nt = threads < 1 ? 1 : (size_t) threads;
    if(cores > 0) nt = std::min(nt, cores);
#ifdef HYPERCOM_SCREEN_WIDE
    const bool narrow = false;          // test builds: the uint64 counts that grids of 2^32 entries or more use
#else
    const bool narrow = lay.total < ((uint64_t) 1 << 32);
#endif
    const double ids = (double) detail::id_count(lay, in) * sizeof(uint16_t);
    const size_t k = id_budget > 0 ? (size_t) std::min<double>((double) nt, std::max(1.0, std::ceil((double) nt * ids / id_budget))) : 1;
    if(narrow) detail::screen_teams<uint32_t>(lay, in, out, nt, k, step, kept, check);
    else detail::screen_teams<uint64_t>(lay, in, out, nt, k, step, kept, check);
  }

 private:
  detail::Layout lay;
  detail::Input in;

  // The blocks' layout, after checking the inputs: matching sizes, sample ids positive, gene indices in range
  static detail::Layout checked_layout(const GridArgs &x){
    const size_t n = x.A_rows, G = x.G;
    if(x.B_cols != n || x.n != n || x.G_rec != G){
      throw std::invalid_argument("grid screening: A needs one row, B one column and sample one id per cell, and lig and rec the same "
                                  "length");
    }
    detail::check_samples(x.sample, x.n, "grid screening");
    for(size_t g = 0; g < G; ++g){
      if(x.lig[g] < 0 || (size_t) x.lig[g] >= x.A_cols || x.rec[g] < 0 || (size_t) x.rec[g] >= x.B_rows){
        throw std::invalid_argument("grid screening: a ligand or receptor index is out of range (lig: 0-based columns of A, rec: 0-based "
                                    "rows of B)");
      }
    }

    return detail::make_layout(x.sample, n);
  }

  void check_rank_sums() const {
    size_t biggest = 0;
    for(const auto &m : lay.members) biggest = std::max(biggest, m.size());
    if((double) biggest * (double) lay.total >= detail::RANK_SUM_MAX){
      throw std::invalid_argument("grid screening: a sample is too big (its cells times the sum of squared sample sizes must stay below "
                                  "9.2e18); split it into smaller samples");
    }
  }
};

}  // namespace
}  // namespace hc

#endif
