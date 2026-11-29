// platform_impl.h: what the kernels ask of the operating system, defined here; include it in exactly one translation unit of the host,
// one without R's headers (windows.h and R's headers both define ERROR and other names).
//
// lower_thread_priority (declared in threads.h): lowers the scheduling priority of a kernel worker thread, so a run on all cores
// leaves the computer responsive: other programs get the CPU first and the workers take what is left (on an idle computer they run
// as fast as before). Outputs do not depend on it. Best effort: a call the system refuses changes nothing.
// physical_memory_bytes (platform.h): the computer's physical memory.
#ifndef HYPERCOM_PLATFORM_IMPL_H
#define HYPERCOM_PLATFORM_IMPL_H

#include "platform.h"
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#if defined(__linux__)
#include <cerrno>
#include <sys/resource.h>
#include <sys/syscall.h>
#elif defined(__APPLE__) && defined(__has_include)
#if __has_include(<pthread/qos.h>)
#include <pthread.h>
#include <pthread/qos.h>
#define HYPERCOM_QOS 1
#endif
#endif
#endif

namespace hc {

const int NICE_STEP = 5;                // Linux: how much nicer than the host process a worker runs (19 is the nicest)
const int QOS_STEP = -5;                // macOS: priority below the default class, which keeps the performance cores (the
                                        // utility class would move the workers to the efficiency cores)

// Called by each worker thread once, at its start; the host's own thread keeps its priority
void lower_thread_priority(){
#if defined(_WIN32)
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
  const id_t tid = (id_t) syscall(SYS_gettid);
  errno = 0;
  const int nice = getpriority(PRIO_PROCESS, tid);
  if(errno == 0) setpriority(PRIO_PROCESS, tid, nice + NICE_STEP > 19 ? 19 : nice + NICE_STEP);
#elif defined(HYPERCOM_QOS)
  pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, QOS_STEP);
#endif
}

double physical_memory_bytes(){
#ifdef _WIN32
  MEMORYSTATUSEX m;
  m.dwLength = sizeof m;
  if(!GlobalMemoryStatusEx(&m)) return -1;
  return (double) m.ullTotalPhys;
#else
  const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
  if(pages <= 0 || size <= 0) return -1;
  return (double) pages * (double) size;
#endif
}

}  // namespace hc

#endif
