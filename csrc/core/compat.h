// compat.h: what the kernels need beyond standard C++ (GCC and clang builtins, x86 detection), with the MSVC equivalents, so the core
// builds with R's compilers (GCC, clang), with clang-cl (Python wheels on Windows) and with MSVC. Integer and IEEE double operations
// only: every branch gives the same bits.
#ifndef HYPERCOM_COMPAT_H
#define HYPERCOM_COMPAT_H

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#define HYPERCOM_MSVC 1
#include <intrin.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <xmmintrin.h>
#include <emmintrin.h>
#define HYPERCOM_X86 1
#endif

#ifdef HYPERCOM_MSVC
#define HYPERCOM_NOINLINE __declspec(noinline)
#else
#define HYPERCOM_NOINLINE __attribute__((noinline))
#endif

namespace hc {

// Leading zero bits of x != 0
inline int clz64(uint64_t x){
#ifdef HYPERCOM_MSVC
  unsigned long k;
  _BitScanReverse64(&k, x);
  return 63 - (int) k;
#else
  return __builtin_clzll(x);
#endif
}

// Hint to load the cache line holding p (no effect on results; a no-op where there is no prefetch instruction)
inline void prefetch(const void *p){
#if defined(HYPERCOM_MSVC) && defined(HYPERCOM_X86)
  _mm_prefetch((const char *) p, _MM_HINT_T0);
#elif !defined(HYPERCOM_MSVC)
  __builtin_prefetch(p);
#else
  (void) p;
#endif
}

}  // namespace hc

#endif
