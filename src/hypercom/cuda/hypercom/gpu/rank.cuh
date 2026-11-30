// gpu/rank.cuh: bucket ranking's per-bucket kernels (CUDA with CUB block primitives from CuPy's CCCL headers, compiled at run time by
// NVRTC in the Python port): each bucket's entries ranked in one CTA by distribution counting, CUB's radix sort for crowded buckets.
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_discontinuity.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
typedef unsigned long long u64;
typedef long long i64;
#define IDX_BITS 14

struct KeyNe {
  __device__ __forceinline__ bool operator()(const u64 &a, const u64 &b) const { return (a >> IDX_BITS) != (b >> IDX_BITS); }
};
struct Min64 {
  __device__ __forceinline__ u64 operator()(const u64 &a, const u64 &b) const { return a < b ? a : b; }
};
struct Max64 {
  __device__ __forceinline__ u64 operator()(const u64 &a, const u64 &b) const { return a > b ? a : b; }
};
struct MaxOp {
  __device__ __forceinline__ int operator()(const int &a, const int &b) const { return a > b ? a : b; }
};
struct MaxU {
  __device__ __forceinline__ unsigned operator()(const unsigned &a, const unsigned &b) const { return a > b ? a : b; }
};
#ifndef COUNTED
#define COUNTED 1
#endif

// A rank added to its entry's row and column: from its position in the layout's blocks (PAIR false: bpos as uint32), or from its
// cell pair (PAIR true: bpos as uint64, row << 32 | column, the sweep kernels' ranking passes), plus rbase
template <bool PAIR>
__device__ __forceinline__ void add_rank(const void *bpos, unsigned at, u64 rank, const i64 *sizes, const i64 *starts, const i64 *offsets,
                                         int nblocks, u64 *row_sum, u64 *col_sum, u64 rbase){
  if(PAIR){
    const u64 p = ((const u64 *) bpos)[at];
    atomicAdd(row_sum + (p >> 32), rank + rbase);
    atomicAdd(col_sum + (p & 0xFFFFFFFFULL), rank + rbase);
    return;
  }
  const u64 pos = ((const unsigned *) bpos)[at];
  int blk = 0;
  while(blk + 1 < nblocks && (u64) offsets[blk + 1] <= pos) ++blk;
  const unsigned q = (unsigned) (pos - (u64) offsets[blk]), sz = (unsigned) sizes[blk], jj = q / sz, ii = q - jj * sz;
  atomicAdd(row_sum + starts[blk] + ii, rank);
  atomicAdd(col_sum + starts[blk] + jj, rank);
}

// One bucket in one CTA: its keys relative to the bucket's least, shifted above their index in the bucket, radix-sorted over the key
// bits only (CUB, stable); each sorted entry's run start (a max-scan of head positions) is its min rank - 1 within the bucket, plus
// the entries of the buckets below (start). Buckets wider than 64 - IDX_BITS bits go to the fallback list (wide).
template <int TH, int IPT, bool PAIR = false>
__device__ __forceinline__ void rank_bucket(const unsigned *list, const unsigned *nl, int which, const unsigned *start, const u64 *bkeys,
                                            const void *bpos, const i64 *sizes, const i64 *starts, const i64 *offsets, int nblocks,
                                            u64 *row_sum, u64 *col_sum, unsigned *wide, unsigned *nwide, char *smem, u64 rbase = 0){
  typedef cub::BlockRadixSort<u64, TH, IPT> Sort;
  typedef cub::BlockReduce<u64, TH> Red;
  typedef cub::BlockDiscontinuity<u64, TH> Disc;
  typedef cub::BlockScan<int, TH> Scan;
  union Tmp {
    typename Sort::TempStorage s;
    typename Red::TempStorage r;
    typename Disc::TempStorage d;
    typename Scan::TempStorage c;
  };
  Tmp &tmp = *reinterpret_cast<Tmp *>(smem);
  __shared__ u64 mm[2];
  const unsigned d = list[blockIdx.x], b0 = start[d];
  const int m = (int) (start[d + 1] - b0);
  u64 it[IPT];
  u64 kmn = ~0ULL, kmx = 0;
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = threadIdx.x * IPT + i;
    it[i] = j < m ? bkeys[b0 + j] : 0ULL;
    if(j < m){
      kmn = min(kmn, it[i]);
      kmx = max(kmx, it[i]);
    }
  }
  const u64 bmn = Red(tmp.r).Reduce(kmn, Min64());
  __syncthreads();
  const u64 bmx = Red(tmp.r).Reduce(kmx, Max64());
  if(threadIdx.x == 0){
    mm[0] = bmn;
    mm[1] = bmx;
  }
  __syncthreads();
  const u64 kmin = mm[0], range = mm[1] - kmin;
  const int nbits = range ? 64 - __clzll((long long) range) : 0;
  if(nbits > 64 - IDX_BITS){
    if(threadIdx.x == 0) wide[atomicAdd(nwide, 1u)] = d;
    return;
  }
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = threadIdx.x * IPT + i;
    it[i] = j < m ? ((it[i] - kmin) << IDX_BITS) | (u64) j : ~0ULL;
  }
  __syncthreads();
  if(nbits > 0) Sort(tmp.s).Sort(it, IDX_BITS, IDX_BITS + nbits);
  __syncthreads();
  int flag[IPT];
  Disc(tmp.d).FlagHeads(flag, it, KeyNe());
  __syncthreads();
  int hp[IPT];
#pragma unroll
  for(int i = 0; i < IPT; ++i) hp[i] = flag[i] ? (int) (threadIdx.x * IPT + i) : 0;
  Scan(tmp.c).InclusiveScan(hp, hp, MaxOp());
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int p = threadIdx.x * IPT + i;
    if(p >= m) continue;
    const unsigned j = (unsigned) (it[i] & ((1ULL << IDX_BITS) - 1ULL));
    add_rank<PAIR>(bpos, b0 + j, (u64) b0 + (u64) hp[i], sizes, starts, offsets, nblocks, row_sum, col_sum, rbase);
  }
}

// The same ranks by distribution counting (Seward's / Knuth's counting sort, as on the vector machines): the bucket's keys relative
// to its least are cut by their top SUB_BITS bits into sub-buckets counted in shared memory; an exclusive scan gives each sub-bucket's
// first rank and an entry's rank in the bucket is that plus the keys of its sub-bucket below it (compared one by one; sub-buckets
// hold ~1-2 keys). A sub-bucket above SUB_CAP keys (ties, clusters) sends the bucket to the CUB sort (rank_bucket). Returns false then.
#define SUB_BITS 11
#define NSUB (1 << SUB_BITS)
#define SUB_CAP 64

template <int TH, int IPT>
struct CountSm {
  unsigned hist[NSUB];
  u64 arr[TH * IPT];
  union {
    typename cub::BlockReduce<u64, TH>::TempStorage r;
    typename cub::BlockScan<unsigned, TH>::TempStorage c;
    typename cub::BlockReduce<unsigned, TH>::TempStorage u;
  } t;
  u64 mm[2];
  unsigned big;
};

template <int TH, int IPT, bool PAIR = false>
__device__ __forceinline__ bool rank_counted(unsigned d, const unsigned *start, const u64 *bkeys, const void *bpos, const i64 *sizes,
                                             const i64 *starts, const i64 *offsets, int nblocks, u64 *row_sum, u64 *col_sum,
                                             unsigned *wide, unsigned *nwide, char *smem, u64 rbase = 0){
  typedef cub::BlockReduce<u64, TH> Red;
  typedef cub::BlockScan<unsigned, TH> Scan;
  typedef cub::BlockReduce<unsigned, TH> RedU;
  constexpr int PER = NSUB / TH;
  CountSm<TH, IPT> &sm = *reinterpret_cast<CountSm<TH, IPT> *>(smem);
  const unsigned b0 = start[d];
  const int m = (int) (start[d + 1] - b0);
  u64 it[IPT];
  u64 kmn = ~0ULL, kmx = 0;
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = i * TH + threadIdx.x;
    it[i] = j < m ? bkeys[b0 + j] : 0ULL;
    if(j < m){
      kmn = min(kmn, it[i]);
      kmx = max(kmx, it[i]);
    }
  }
#pragma unroll
  for(int q = 0; q < PER; ++q) sm.hist[threadIdx.x * PER + q] = 0;
  const u64 bmn = Red(sm.t.r).Reduce(kmn, Min64());
  __syncthreads();
  const u64 bmx = Red(sm.t.r).Reduce(kmx, Max64());
  if(threadIdx.x == 0){
    sm.mm[0] = bmn;
    sm.mm[1] = bmx;
  }
  __syncthreads();
  const u64 kmin = sm.mm[0], range = sm.mm[1] - kmin;
  const int nbits = range ? 64 - __clzll((long long) range) : 0, sh = nbits > SUB_BITS ? nbits - SUB_BITS : 0;
  unsigned li[IPT];
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = i * TH + threadIdx.x;
    if(j < m){
      it[i] -= kmin;
      li[i] = atomicAdd(sm.hist + (unsigned) (it[i] >> sh), 1u);
    }
  }
  __syncthreads();
  unsigned h[PER], tot = 0, hmax = 0;
#pragma unroll
  for(int q = 0; q < PER; ++q){
    h[q] = sm.hist[threadIdx.x * PER + q];
    tot += h[q];
    hmax = max(hmax, h[q]);
  }
  unsigned base;
  Scan(sm.t.c).ExclusiveSum(tot, base);
  __syncthreads();
  const unsigned bmaxh = RedU(sm.t.u).Reduce(hmax, MaxU());
  if(threadIdx.x == 0) sm.big = bmaxh;
  __syncthreads();
  if(sm.big > SUB_CAP) return false;
#pragma unroll
  for(int q = 0; q < PER; ++q){
    sm.hist[threadIdx.x * PER + q] = base;
    base += h[q];
  }
  __syncthreads();
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = i * TH + threadIdx.x;
    if(j < m) sm.arr[sm.hist[(unsigned) (it[i] >> sh)] + li[i]] = it[i];
  }
  __syncthreads();
#pragma unroll
  for(int i = 0; i < IPT; ++i){
    const int j = i * TH + threadIdx.x;
    if(j >= m) continue;
    const unsigned dg = (unsigned) (it[i] >> sh), sb = sm.hist[dg], se = dg + 1 < NSUB ? sm.hist[dg + 1] : (unsigned) m;
    unsigned less = 0;
    for(unsigned q = sb; q < se; ++q) less += sm.arr[q] < it[i];
    add_rank<PAIR>(bpos, b0 + j, (u64) b0 + (u64) sb + (u64) less, sizes, starts, offsets, nblocks, row_sum, col_sum, rbase);
  }
  return true;
}

#define RANK_ARGS const unsigned *list, const unsigned *nl, const unsigned *start, const u64 *bkeys, const unsigned *bpos, \
                  const i64 *sizes, const i64 *starts, const i64 *offsets, int nblocks, u64 *row_sum, u64 *col_sum, unsigned *wide, \
                  unsigned *nwide

extern "C" __global__ void __launch_bounds__(256) rank_buckets0(RANK_ARGS){
  extern __shared__ __align__(16) char smem[];
  if(blockIdx.x >= nl[0]) return;
  const unsigned d = list[blockIdx.x];
  if(COUNTED && rank_counted<256, 16>(d, start, bkeys, bpos, sizes, starts, offsets, nblocks, row_sum, col_sum, wide, nwide, smem)) return;
  __syncthreads();
  rank_bucket<256, 16>(list, nl, 0, start, bkeys, bpos, sizes, starts, offsets, nblocks, row_sum, col_sum, wide, nwide, smem);
}

extern "C" __global__ void __launch_bounds__(512) rank_buckets1(RANK_ARGS){
  extern __shared__ __align__(16) char smem[];
  if(blockIdx.x >= nl[1]) return;
  const unsigned d = list[blockIdx.x];
  if(COUNTED && rank_counted<512, 16>(d, start, bkeys, bpos, sizes, starts, offsets, nblocks, row_sum, col_sum, wide, nwide, smem)) return;
  __syncthreads();
  rank_bucket<512, 16>(list, nl, 1, start, bkeys, bpos, sizes, starts, offsets, nblocks, row_sum, col_sum, wide, nwide, smem);
}

// The sweep kernels' ranking passes: the same per-bucket ranking with each entry's cell pair (bpos: uint64) and the keys below the
// pass (rbase) added to the rank
#define PAIR_ARGS const unsigned *list, const unsigned *nl, const unsigned *start, const u64 *bkeys, const u64 *bpos, u64 *row_sum, \
                  u64 *col_sum, unsigned *wide, unsigned *nwide, u64 rbase

extern "C" __global__ void __launch_bounds__(256) rank_pairs0(PAIR_ARGS){
  extern __shared__ __align__(16) char smem[];
  if(blockIdx.x >= nl[0]) return;
  const unsigned d = list[blockIdx.x];
  if(COUNTED && rank_counted<256, 16, true>(d, start, bkeys, bpos, 0, 0, 0, 0, row_sum, col_sum, wide, nwide, smem, rbase)) return;
  __syncthreads();
  rank_bucket<256, 16, true>(list, nl, 0, start, bkeys, bpos, 0, 0, 0, 0, row_sum, col_sum, wide, nwide, smem, rbase);
}

extern "C" __global__ void __launch_bounds__(512) rank_pairs1(PAIR_ARGS){
  extern __shared__ __align__(16) char smem[];
  if(blockIdx.x >= nl[1]) return;
  const unsigned d = list[blockIdx.x];
  if(COUNTED && rank_counted<512, 16, true>(d, start, bkeys, bpos, 0, 0, 0, 0, row_sum, col_sum, wide, nwide, smem, rbase)) return;
  __syncthreads();
  rank_bucket<512, 16, true>(list, nl, 1, start, bkeys, bpos, 0, 0, 0, 0, row_sum, col_sum, wide, nwide, smem, rbase);
}

extern "C" __global__ void smem_bytes(unsigned *out){
  typedef cub::BlockRadixSort<u64, 256, 16> S0;
  typedef cub::BlockRadixSort<u64, 512, 16> S1;
  typedef cub::BlockReduce<u64, 256> R0;
  typedef cub::BlockReduce<u64, 512> R1;
  typedef cub::BlockDiscontinuity<u64, 256> D0;
  typedef cub::BlockDiscontinuity<u64, 512> D1;
  typedef cub::BlockScan<int, 256> C0;
  typedef cub::BlockScan<int, 512> C1;
  union T0 { S0::TempStorage s; R0::TempStorage r; D0::TempStorage d; C0::TempStorage c; };
  union T1 { S1::TempStorage s; R1::TempStorage r; D1::TempStorage d; C1::TempStorage c; };
  const unsigned c0 = sizeof(CountSm<256, 16>), c1 = sizeof(CountSm<512, 16>);
  out[0] = c0 > sizeof(T0) ? c0 : (unsigned) sizeof(T0);
  out[1] = c1 > sizeof(T1) ? c1 : (unsigned) sizeof(T1);
}
