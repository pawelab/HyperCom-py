// threads.h: the worker threads of the kernels (score.h, screen.h, influence.h)
//
// The calling thread does no kernel work: it starts the workers, then waits for them and asks the host (R or Python) every POLL_MS
// whether the user has interrupted (Ctrl-C, Esc), through the host's InterruptFn, which only the host's main thread may call. A worker
// that throws, a thread that cannot start, or an interrupt sets Stop::failed, which the workers check at their barriers and between
// work units, and return. After the join the calling thread throws the first error as std::runtime_error (OutOfMemory when it was
// std::bad_alloc), or the interrupt as Interrupted, which the host turns into its own error or interrupt, so nothing a worker does can
// end the host's session.
// Workers run at a lower scheduling priority than other programs (platform_impl.h), so a run on all cores leaves the computer
// responsive.
#ifndef HYPERCOM_THREADS_H
#define HYPERCOM_THREADS_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace hc {

const int POLL_MS = 100;                // how often the waiting thread asks the host for an interrupt

// The host's check: whether the user has interrupted (true once per interrupt); the host's main thread only. nullptr: never
typedef bool (*InterruptFn)();

// What a run that the user interrupted throws, and a run that ran out of memory
struct Interrupted : std::exception {
  const char *what() const noexcept override {
    return "interrupted";
  }
};
struct OutOfMemory : std::runtime_error {
  explicit OutOfMemory(const std::string &msg) : std::runtime_error(msg) {}
};

// Lowers the calling worker thread's scheduling priority, so other programs stay responsive (platform_impl.h)
void lower_thread_priority();

// The host's check at most every POLL_MS, for work that runs on the calling thread between its units
class Poll {
 public:
  explicit Poll(InterruptFn fn) : check(fn) {}

  bool operator()(){
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    if(now < next) return false;
    next = now + std::chrono::milliseconds(POLL_MS);
    return check && check();
  }

 private:
  InterruptFn check;
  std::chrono::steady_clock::time_point next = std::chrono::steady_clock::now() + std::chrono::milliseconds(POLL_MS);
};

// Why a run ended early. failed is set once: by the first worker error (its message kept), by a thread that could not start, or by
// an interrupt
class Stop {
 public:
  std::atomic<bool> failed{false};
  const InterruptFn check;              // the host's interrupt check, asked by run_threads' waiting thread

  explicit Stop(InterruptFn fn) : check(fn) {}

  // In a worker's catch(...): records the exception being handled if it is the first failure
  void caught() noexcept {
    try {
      throw;
    } catch(const std::bad_alloc &){
      set("not enough memory; use fewer threads or close other programs", true);
    } catch(const std::exception &e){
      set(e.what());
    } catch(...){
      set("internal error (an unknown exception), please report at https://github.com/pawelab/HyperCom/issues");
    }
  }

  void set(const char *msg, bool memory=false) noexcept {
    if(failed.exchange(true)) return;
    out_of_memory = memory;
    try {
      message = msg;
    } catch(...){}                      // noexcept: without memory for the text, failed is still set
  }

  // Calling thread only
  void interrupt() noexcept {
    interrupted = true;
    failed.store(true);
  }
  bool was_interrupted() const {
    return interrupted;
  }

  // Calling thread, after the join: Interrupted, or the error "what: message"
  void raise(const char *what) const {
    if(interrupted) throw Interrupted();
    if(!failed.load()) return;
    if(out_of_memory) throw OutOfMemory(std::string(what) + ": " + message);
    throw std::runtime_error(std::string(what) + ": " + message);
  }

 private:
  std::string message;                  // written by the thread that set failed, read after the join
  bool out_of_memory = false;
  bool interrupted = false;
};

const unsigned SPIN = 100;              // busy-wait rounds before a thread waiting at a barrier yields

// The members of a team wait here for each other: they spin, then yield after SPIN rounds. wait returns false once the run has
// failed (Stop::failed), which also ends the wait of members whose team will never be complete; sync throws instead, for code that
// unwinds to run_threads.
class Barrier {
 public:
  explicit Barrier(size_t members) : n(members) {}

  bool wait(const std::atomic<bool> &failed){
    const size_t ph = phase.load(std::memory_order_acquire);
    if(count.fetch_add(1, std::memory_order_acq_rel) + 1 == n){
      count.store(0, std::memory_order_relaxed);
      phase.store(ph + 1, std::memory_order_release);
      return !failed.load();
    }
    for(unsigned spin = 0; phase.load(std::memory_order_acquire) == ph; spin += spin <= SPIN){
      if(failed.load(std::memory_order_relaxed)) return false;
      if(spin > SPIN) std::this_thread::yield();
    }
    return !failed.load();
  }

  void sync(const std::atomic<bool> &failed){
    if(!wait(failed)) throw std::runtime_error("stopped: another thread failed");
  }

 private:
  const size_t n;
  std::atomic<size_t> count{0}, phase{0};
};

// fn(k) on n threads, k = 0..n-1, while the calling thread waits and polls for an interrupt. A thread that cannot start fails the run
// (the members of a team wait for each other at barriers, so a team cannot run short); the threads that did start see failed and
// return.
template <class Fn> void run_threads(size_t n, Stop &stop, Fn fn){
  std::mutex mu;
  std::condition_variable cv;
  size_t done = 0;
  auto body = [&](size_t k){
    try {
      lower_thread_priority();
      fn(k);
    } catch(...){
      stop.caught();
    }
    std::lock_guard<std::mutex> lock(mu);
    ++done;
    cv.notify_one();
  };
  std::vector<std::thread> pool;
  try {
    pool.reserve(n);
    for(size_t k = 0; k < n; ++k) pool.emplace_back(body, k);
  } catch(...){
    char msg[64];
    std::snprintf(msg, sizeof msg, "could not start %d threads; use fewer threads", (int) n);
    stop.set(msg);
  }
  {
    std::unique_lock<std::mutex> lock(mu);
    while(!cv.wait_for(lock, std::chrono::milliseconds(POLL_MS), [&]{ return done == pool.size(); })){
      lock.unlock();
      if(!stop.was_interrupted() && stop.check && stop.check()) stop.interrupt();
      lock.lock();
    }
  }
  for(std::thread &th : pool) th.join();
}

}  // namespace hc

#endif
