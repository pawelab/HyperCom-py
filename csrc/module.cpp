// module.cpp: hypercom._core, the shared C++ core (csrc/core, vendored from hypercom-core) as a Python extension module (nanobind).
// Arrays in: blocks, keys, tiles 1-d C-contiguous; A (cells x ligand genes) and B (receptor genes x cells) Fortran-ordered (R's
// column-major); sample, lig, rec int32 (sample ids from 1, lig / rec 0-based, -1 for the network grid). Outputs: Fortran-ordered
// cells x grids float64 arrays the caller made (zeros for scoring). No conversion of the big arrays: a wrong dtype or order is a
// TypeError, never a hidden copy. The kernels run without the GIL; every 100 ms the waiting thread takes it to check for Ctrl-C, which
// stops the run and raises KeyboardInterrupt. Errors: ValueError (bad arguments), MemoryError, RuntimeError.
#include <Python.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include "core/platform.h"
#include "core/threads.h"
#include "kernels.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <class T> using Vec = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T> using Out1 = nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Mat = nb::ndarray<const double, nb::ndim<2>, nb::f_contig, nb::device::cpu>;
using Out = nb::ndarray<double, nb::ndim<2>, nb::f_contig, nb::device::cpu>;

// Whether the user pressed Ctrl-C: the calling thread takes the GIL for the check; a pending KeyboardInterrupt stays set for raise
bool py_interrupted(){
  nb::gil_scoped_acquire gil;
  return PyErr_CheckSignals() != 0;
}

// fn() without the GIL; an interrupt raises the KeyboardInterrupt the check left pending
template <class Fn> void run_released(Fn fn){
  try {
    nb::gil_scoped_release nogil;
    fn();
  } catch(const hc::Interrupted &){
    throw nb::python_error();
  }
}

hc::GridArgs grid_args(const Mat &A, const Mat &B, const Vec<int32_t> &sample, const Vec<int32_t> &lig, const Vec<int32_t> &rec){
  return {A.data(), A.shape(0), A.shape(1), B.data(), B.shape(0), B.shape(1), sample.data(), sample.shape(0), lig.data(), rec.data(),
          lig.shape(0), rec.shape(0)};
}

void check_out(const Out &x, size_t n, size_t G, const char *name){
  if(x.shape(0) != n || x.shape(1) != G){
    throw std::invalid_argument(std::string(name) + " must be cells x grids (" + std::to_string(n) + " x " + std::to_string(G) + ")");
  }
}

void score_blocks_py(const Vec<double> &blocks, const Mat &A, const Mat &B, const Vec<int32_t> &sample, const Vec<int32_t> &lig,
                     const Vec<int32_t> &rec, int threads, int passes, Out sender, Out receiver){
  check_out(sender, sample.shape(0), lig.shape(0), "sender");
  check_out(receiver, sample.shape(0), lig.shape(0), "receiver");
  const hc::GridArgs x = grid_args(A, B, sample, lig, rec);
  run_released([&]{ score_blocks(x, blocks.data(), blocks.shape(0), passes, threads, sender.data(), receiver.data(), py_interrupted); });
}

void score_lambda_py(const Vec<uint8_t> &bytes, const Vec<double> &base, const Vec<double> &toff, const Vec<double> &D, const Mat &A,
                     const Mat &B, const Vec<int32_t> &sample, const Vec<int32_t> &lig, const Vec<int32_t> &rec, int threads, int p,
                     int passes, Out sender, Out receiver){
  check_out(sender, sample.shape(0), lig.shape(0), "sender");
  check_out(receiver, sample.shape(0), lig.shape(0), "receiver");
  const hc::GridArgs x = grid_args(A, B, sample, lig, rec);
  run_released([&]{
    score_lambda(x, reinterpret_cast<const char *>(bytes.data()), bytes.shape(0), base.data(), base.shape(0), toff.data(), toff.shape(0),
                 D.data(), D.shape(0), p, passes, threads, sender.data(), receiver.data(), py_interrupted);
  });
}

void screen_blocks_py(const Vec<double> &blocks, const Mat &A, const Mat &B, const Vec<int32_t> &sample, const Vec<int32_t> &lig,
                      const Vec<int32_t> &rec, int threads, double id_budget, bool keep, Out slo, Out shi, Out rlo, Out rhi){
  const size_t n = A.shape(0), G = lig.shape(0);
  check_out(slo, n, G, "sender_lo");
  check_out(shi, n, G, "sender_hi");
  check_out(rlo, n, G, "receiver_lo");
  check_out(rhi, n, G, "receiver_hi");
  const hc::GridArgs x = grid_args(A, B, sample, lig, rec);
  double *out[4] = {slo.data(), shi.data(), rlo.data(), rhi.data()};
  run_released([&]{ screen_blocks(x, blocks.data(), blocks.shape(0), threads, id_budget, keep, out, py_interrupted); });
}

void screen_lambda_py(const Vec<uint8_t> &bytes, const Vec<double> &base, const Vec<double> &toff, const Vec<double> &D, const Mat &A,
                      const Mat &B, const Vec<int32_t> &sample, const Vec<int32_t> &lig, const Vec<int32_t> &rec, int threads,
                      double id_budget, bool keep, int p, Out slo, Out shi, Out rlo, Out rhi){
  const size_t n = A.shape(0), G = lig.shape(0);
  check_out(slo, n, G, "sender_lo");
  check_out(shi, n, G, "sender_hi");
  check_out(rlo, n, G, "receiver_lo");
  check_out(rhi, n, G, "receiver_hi");
  const hc::GridArgs x = grid_args(A, B, sample, lig, rec);
  double *out[4] = {slo.data(), shi.data(), rlo.data(), rhi.data()};
  run_released([&]{
    screen_lambda(x, reinterpret_cast<const char *>(bytes.data()), bytes.shape(0), base.data(), base.shape(0), toff.data(), toff.shape(0),
                  D.data(), D.shape(0), p, threads, id_budget, keep, out, py_interrupted);
  });
}

nb::tuple make_buckets_py(const Vec<uint64_t> &keys, Out1<uint64_t> cell_base, Out1<uint64_t> cell_shift){
  if(cell_base.shape(0) < coarse_cells() || cell_shift.shape(0) < coarse_cells()){
    throw std::invalid_argument("cell_base and cell_shift need " + std::to_string(coarse_cells()) + " entries");
  }
  const BucketTable t = make_buckets(keys.data(), keys.shape(0), cell_base.data(), cell_shift.data());
  return nb::make_tuple(t.lo, t.cshift, t.mask, t.ncoarse, t.nb);
}

// The bucket tables of many grids at once (GPU screening): row g of keys holds grid g's n sampled keys; its table goes to row g of
// cell_base / cell_shift and (lo, cshift, mask, ncoarse, nb) to row g of params. Without the GIL, on up to `threads` threads
using Mat64 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Out64 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

void make_buckets_batch_py(const Mat64 &keys, size_t n, Out64 cell_base, Out64 cell_shift, Out64 params, int threads){
  const size_t G = keys.shape(0), cells = coarse_cells();
  if(n > keys.shape(1) || cell_base.shape(0) < G || cell_shift.shape(0) < G || params.shape(0) < G || cell_base.shape(1) < cells ||
     cell_shift.shape(1) < cells || params.shape(1) < 5){
    throw std::invalid_argument("make_buckets_batch: arrays too small");
  }
  const uint64_t *k = keys.data();
  uint64_t *cb = cell_base.data(), *cs = cell_shift.data(), *pr = params.data();
  const size_t kst = keys.shape(1), cbst = cell_base.shape(1), csst = cell_shift.shape(1), prst = params.shape(1);
  nb::gil_scoped_release nogil;
  std::atomic<size_t> next{0};
  auto work = [&](){
    for(size_t g = next++; g < G; g = next++){
      const BucketTable t = make_buckets(k + g * kst, n, cb + g * cbst, cs + g * csst);
      uint64_t *p = pr + g * prst;
      p[0] = t.lo;
      p[1] = (uint64_t) t.cshift;
      p[2] = t.mask;
      p[3] = (uint64_t) t.ncoarse;
      p[4] = (uint64_t) t.nb;
    }
  };
  const int T = (int) std::max<size_t>(1, std::min<size_t>(G, (size_t) std::max(1, threads)));
  std::vector<std::thread> pool;
  for(int i = 1; i < T; ++i) pool.emplace_back(work);
  work();
  for(auto &th : pool) th.join();
}

void fixlog52_py(const Vec<double> &x, Out1<int64_t> out){
  if(out.shape(0) != x.shape(0)) throw std::invalid_argument("out must be as long as x");
  for(size_t k = 0; k < x.shape(0); ++k){
    if(!(x.data()[k] > 0) || !std::isfinite(x.data()[k])) throw std::invalid_argument("fixlog52 needs positive finite values");
  }
  fixlog52(x.data(), x.shape(0), out.data());
}

// The mean of x as R's mean() gives it: the exact sum (compensated, double-double) divided once, then corrected by the remainder of
// (hi + lo) - q n with q n split exactly (Dekker); NaN if any is NaN, NaN when empty. Compiled without contraction into fused
// multiply-adds (-ffp-contract=off; MSVC does not contract by default), which would change the error terms
double r_mean(const Vec<double> &v){
  const size_t len = v.shape(0);
  const double *x = v.data();
  if(len == 0) return NAN;
  double hi = 0, lo = 0;
  for(size_t k = 0; k < len; ++k){
    const double s = hi + x[k], bb = s - hi;
    lo += (hi - (s - bb)) + (x[k] - bb);
    hi = s;
  }
  const double n = (double) len;
  if(!std::isfinite(hi)) return hi / n;
  const double q = hi / n;
  double c = 134217729.0 * q;
  const double qh = c - (c - q), ql = q - qh;
  c = 134217729.0 * n;
  const double nh = c - (c - n), nl = n - nh;
  const double p = q * n;
  const double e = ((qh * nh - p) + qh * nl + ql * nh) + ql * nl;
  const double r = (hi - p) - e + lo;

  return q + r / n;
}

HSlots h_slots(const Vec<int32_t> &hp, const Vec<int32_t> &hi, const Vec<double> &hx, size_t n){
  return {hp.data(), hi.data(), hx.data(), hp.shape(0), hi.shape(0) == hx.shape(0) ? hi.shape(0) : (size_t) -1, n};
}

void check_len(size_t got, size_t want, const char *what){
  if(got != want) throw std::invalid_argument(std::string(what) + " must have " + std::to_string(want) + " entries");
}

void woodbury_delta_c_py(const Vec<int32_t> &hp, const Vec<int32_t> &hi, const Vec<double> &hx, size_t n, const Vec<double> &rs, double r,
                         int threads, Out1<double> delta, Out C){
  if(hi.shape(0) != hx.shape(0)) throw std::invalid_argument("H must be the slots of a node x hyperedge dgCMatrix");
  const size_t E = hp.shape(0) > 0 ? hp.shape(0) - 1 : 0;
  check_len(delta.shape(0), n, "delta");
  if(C.shape(0) != E || C.shape(1) != E) throw std::invalid_argument("C must be hyperedges x hyperedges");
  const HSlots H = h_slots(hp, hi, hx, n);
  run_released([&]{ woodbury_delta_c(H, rs.data(), rs.shape(0), r, threads, delta.data(), C.data(), py_interrupted); });
}

nb::tuple spd_inverse_py(Out C, int threads){
  if(C.shape(0) != C.shape(1)) throw std::invalid_argument("C must be square");
  size_t column = 0;
  double rcond = 0;
  bool pd = false;
  run_released([&]{ pd = spd_inverse(C.data(), C.shape(0), threads, column, rcond, py_interrupted); });

  return nb::make_tuple(pd, column, rcond);
}

void woodbury_z_py(const Vec<int32_t> &hp, const Vec<int32_t> &hi, const Vec<double> &hx, size_t n, const Vec<double> &delta,
                   const Mat &Cinv, const Vec<double> &rs, int threads, Out Z){
  const size_t E = hp.shape(0) > 0 ? hp.shape(0) - 1 : 0;
  check_len(delta.shape(0), n, "delta");
  check_len(rs.shape(0), n, "rs");
  if(Cinv.shape(0) != E || Cinv.shape(1) != E) throw std::invalid_argument("Cinv must be hyperedges x hyperedges");
  if(Z.shape(0) != E || Z.shape(1) != n) throw std::invalid_argument("Z must be hyperedges x nodes");
  const HSlots H = h_slots(hp, hi, hx, n);
  run_released([&]{ woodbury_z(H, delta.data(), Cinv.data(), rs.data(), threads, Z.data(), py_interrupted); });
}

void influence_block_py(const Vec<int32_t> &hp, const Vec<int32_t> &hi, const Vec<double> &hx, size_t n, const Vec<double> &rs,
                        const Vec<double> &delta, const Mat &Z, double r, const Vec<int32_t> &rows, const Vec<int32_t> &cols, int threads,
                        Out out){
  const size_t E = hp.shape(0) > 0 ? hp.shape(0) - 1 : 0;
  check_len(rs.shape(0), n, "rs");
  check_len(delta.shape(0), n, "delta");
  if(Z.shape(0) != E || Z.shape(1) != n) throw std::invalid_argument("Z must have one row per hyperedge and one column per node");
  if(out.shape(0) != rows.shape(0) || out.shape(1) != cols.shape(0)) throw std::invalid_argument("out must be rows x cols");
  const HSlots H = h_slots(hp, hi, hx, n);
  run_released([&]{
    influence_block(H, rs.data(), delta.data(), Z.data(), r, rows.data(), rows.shape(0), cols.data(), cols.shape(0), threads, out.data(),
                    py_interrupted);
  });
}

size_t lambda_layout_py(const Vec<int32_t> &cell, const Vec<int32_t> &sample, size_t n, Out1<double> toff){
  return lambda_layout(cell.data(), cell.shape(0), sample.data(), n, toff.data(), toff.shape(0));
}

size_t sample_blocks_py(const Vec<int32_t> &sample){
  return sample_blocks_count(sample.data(), sample.shape(0));
}

void influence_lambda_py(const Vec<int32_t> &hp, const Vec<int32_t> &hi, const Vec<double> &hx, size_t n, const Vec<double> &rs,
                         const Vec<double> &delta, const Mat &Z, double r, const Vec<int32_t> &cell, const Vec<int32_t> &sample, int p,
                         int threads, Out1<uint8_t> bytes, const Vec<double> &toff, Out1<double> base){
  const size_t E = hp.shape(0) > 0 ? hp.shape(0) - 1 : 0;
  check_len(rs.shape(0), n, "rs");
  check_len(delta.shape(0), n, "delta");
  if(Z.shape(0) != E || Z.shape(1) != n) throw std::invalid_argument("Z must have one row per hyperedge and one column per node");
  check_len(sample.shape(0), cell.shape(0), "sample");
  check_len(base.shape(0), toff.shape(0), "base");
  const HSlots H = h_slots(hp, hi, hx, n);
  run_released([&]{
    influence_lambda(H, rs.data(), delta.data(), Z.data(), r, cell.data(), cell.shape(0), sample.data(), p, threads,
                     reinterpret_cast<char *>(bytes.data()), toff.data(), base.data(), py_interrupted);
  });
}

nb::dict kernel_constants_py(){
  double cache_budget, grid_entry_bytes, pass_slack_div, pass_slack_max;
  int key_bits;
  kernel_constants(cache_budget, grid_entry_bytes, pass_slack_div, pass_slack_max, key_bits);
  nb::dict d;
  d["cache_budget"] = cache_budget;
  d["grid_entry_bytes"] = grid_entry_bytes;
  d["pass_slack_div"] = pass_slack_div;
  d["pass_slack_max"] = pass_slack_max;
  d["key_bits"] = key_bits;
  return d;
}

}  // namespace

NB_MODULE(_core, m){
  m.doc() = "HyperCom's shared C++ core (hypercom-core): grid scoring and screening kernels";
  nb::register_exception_translator([](const std::exception_ptr &p, void *){
    try {
      std::rethrow_exception(p);
    } catch(const hc::OutOfMemory &e){
      PyErr_SetString(PyExc_MemoryError, e.what());
    }
  });

  m.def("score_blocks", &score_blocks_py, "blocks"_a.noconvert(), "A"_a.noconvert(), "B"_a.noconvert(), "sample"_a.noconvert(),
        "lig"_a.noconvert(), "rec"_a.noconvert(), "threads"_a, "passes"_a, "sender"_a.noconvert(), "receiver"_a.noconvert(),
        "Exact sender and receiver scores of grids on the within-sample blocks into sender and receiver");
  m.def("score_lambda", &score_lambda_py, "bytes"_a.noconvert(), "base"_a.noconvert(), "toff"_a.noconvert(), "D"_a.noconvert(),
        "A"_a.noconvert(), "B"_a.noconvert(), "sample"_a.noconvert(), "lig"_a.noconvert(), "rec"_a.noconvert(), "threads"_a, "p"_a,
        "passes"_a, "sender"_a.noconvert(), "receiver"_a.noconvert(),
        "Memory-mode sender and receiver scores from lambda's tiles (base: int64 bits as float64)");
  m.def("screen_blocks", &screen_blocks_py, "blocks"_a.noconvert(), "A"_a.noconvert(), "B"_a.noconvert(), "sample"_a.noconvert(),
        "lig"_a.noconvert(), "rec"_a.noconvert(), "threads"_a, "id_budget"_a, "keep"_a, "sender_lo"_a.noconvert(),
        "sender_hi"_a.noconvert(), "receiver_lo"_a.noconvert(), "receiver_hi"_a.noconvert(),
        "Bounds of the sender and receiver scores of grids on the blocks; keep: keep the bucket ids for the next call");
  m.def("screen_lambda", &screen_lambda_py, "bytes"_a.noconvert(), "base"_a.noconvert(), "toff"_a.noconvert(), "D"_a.noconvert(),
        "A"_a.noconvert(), "B"_a.noconvert(), "sample"_a.noconvert(), "lig"_a.noconvert(), "rec"_a.noconvert(), "threads"_a,
        "id_budget"_a, "keep"_a, "p"_a, "sender_lo"_a.noconvert(), "sender_hi"_a.noconvert(), "receiver_lo"_a.noconvert(),
        "receiver_hi"_a.noconvert(), "Memory-mode bounds from lambda's tiles");
  m.def("screen_release", &screen_release, nb::call_guard<nb::gil_scoped_release>(),
        "Free the bucket ids screening kept (waits for a run that keeps them)");
  m.def("make_buckets", &make_buckets_py, "keys"_a.noconvert(), "cell_base"_a.noconvert(), "cell_shift"_a.noconvert(),
        "R's screening bucket table from sampled keys (0 = not sampled): (lo, cshift, mask, ncoarse, nb)");
  m.def("make_buckets_batch", &make_buckets_batch_py, "keys"_a.noconvert(), "n"_a, "cell_base"_a.noconvert(), "cell_shift"_a.noconvert(),
        "params"_a.noconvert(), "threads"_a, "The bucket tables of many grids' sampled keys (rows), without the GIL");
  m.def("fixlog52", &fixlog52_py, "x"_a.noconvert(), "out"_a.noconvert(), "2^52 ln(x), rounded, from integers alone, into out (int64)");
  m.def("r_mean", &r_mean, "x"_a.noconvert(), "The mean of a float64 array as R's mean() gives it");
  m.def("woodbury_delta_c", &woodbury_delta_c_py, "hp"_a.noconvert(), "hi"_a.noconvert(), "hx"_a.noconvert(), "n"_a,
        "rs"_a.noconvert(), "r"_a, "threads"_a, "delta"_a.noconvert(), "C"_a.noconvert(),
        "Woodbury: Delta from the row sums (checked against the hyperedges) and the lower triangle of C = I - (1 - r) H' Y into C "
        "(zeros, Fortran order); H as the slots of its node x hyperedge CSC matrix");
  m.def("spd_inverse", &spd_inverse_py, "C"_a.noconvert(), "threads"_a,
        "C^-1 in place of the lower triangle of a symmetric positive definite C (Fortran order; both triangles out), the same bits at any "
        "thread count: (positive definite, failing column from 1, reciprocal condition number in the 1-norm)");
  m.def("woodbury_z", &woodbury_z_py, "hp"_a.noconvert(), "hi"_a.noconvert(), "hx"_a.noconvert(), "n"_a, "delta"_a.noconvert(),
        "Cinv"_a.noconvert(), "rs"_a.noconvert(), "threads"_a, "Z"_a.noconvert(),
        "Woodbury: Z = C^-1 Y' D into Z (zeros, hyperedges x nodes, Fortran order)");
  m.def("influence_block", &influence_block_py, "hp"_a.noconvert(), "hi"_a.noconvert(), "hx"_a.noconvert(), "n"_a,
        "rs"_a.noconvert(), "delta"_a.noconvert(), "Z"_a.noconvert(), "r"_a, "rows"_a.noconvert(), "cols"_a.noconvert(),
        "threads"_a, "out"_a.noconvert(), "F[rows, cols] from the woodbury factors into out (Fortran order)");
  m.def("sample_blocks", &sample_blocks_py, "sample"_a.noconvert(), "The number of non-empty samples (blocks)");
  m.def("lambda_layout", &lambda_layout_py, "cell"_a.noconvert(), "sample"_a.noconvert(), "n"_a, "toff"_a.noconvert(),
        "Memory mode: each block's byte offset into toff; returns the bytes of the tiles");
  m.def("influence_lambda", &influence_lambda_py, "hp"_a.noconvert(), "hi"_a.noconvert(), "hx"_a.noconvert(), "n"_a,
        "rs"_a.noconvert(), "delta"_a.noconvert(), "Z"_a.noconvert(), "r"_a, "cell"_a.noconvert(), "sample"_a.noconvert(), "p"_a,
        "threads"_a, "bytes"_a.noconvert(), "toff"_a.noconvert(), "base"_a.noconvert(),
        "Memory mode: lambda's tiles (bytes zeroed, lambda_layout + SLACK) and each block's base (int64 bits as float64)");
  m.attr("SLACK") = (size_t) 8;
  m.def("kernel_constants", &kernel_constants_py, "The kernel constants of memory estimates and batch sizes");
  m.def("physical_memory", &hc::physical_memory_bytes, "Bytes of physical memory, -1 when the system does not tell");
  m.attr("COARSE_CELLS") = coarse_cells();
#if defined(__clang__) && defined(_MSC_VER)
  m.attr("COMPILER") = "clang-cl " __clang_version__;
#elif defined(__clang__)
  m.attr("COMPILER") = "clang " __clang_version__;
#elif defined(__GNUC__)
  m.attr("COMPILER") = "gcc " __VERSION__;
#elif defined(_MSC_VER)
  m.attr("COMPILER") = "msvc " + std::to_string(_MSC_FULL_VER);
#else
  m.attr("COMPILER") = "unknown";
#endif
}
