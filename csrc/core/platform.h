// platform.h: what the kernels ask of the operating system (defined in platform_impl.h)
#ifndef HYPERCOM_PLATFORM_H
#define HYPERCOM_PLATFORM_H

namespace hc {

// Lowers the calling worker thread's scheduling priority (also declared in threads.h)
void lower_thread_priority();

// Bytes of physical memory, or -1 when the system does not tell
double physical_memory_bytes();

}  // namespace hc

#endif
