// hls_compat.h for the software-simulated kernel (sim/): the same names as the package's
// hls_compat.h for g++ (HLS_INT, HLS_UINT, HLS_UNROLL, hls::stream), with one difference
// that makes a task graph runnable: every task is a thread, and hls::stream is a BOUNDED
// FIFO shared between two threads (blocking read and write, non-blocking read_nb/write_nb,
// empty/full), as a FIFO between two hardware tasks is. The package's g++ stream is a
// single-thread unbounded deque that stops the program on a read while empty: right for
// one task's C testbench, unable to run two tasks that feed each other (a framework limitation noted by the study).
//
// Bounded depth: each stream's depth is set by sim_depth() (default 2, the tools' default
// FIFO depth); a run may draw every depth at random to vary the interleaving.
// Deadlock: a watchdog thread (sim_watchdog) aborts the run with the state of every named
// stream when no stream operation happened for a set time while a task is blocked.
//
// This file is the study's own (it is not a copy of the package's); the integer types are
// the package's hls_compat_apint.h, on the include path after this directory.
#ifndef HLS_COMPAT_H
#define HLS_COMPAT_H

#include <stdint.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hls_compat_apint.h"
#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL()

namespace sim {
inline std::atomic<uint64_t> &ops() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline std::atomic<bool> &abort_flag() {
  static std::atomic<bool> a{false};
  return a;
}
struct info {
  std::string name;
  std::function<size_t()> size;
  size_t depth;
};
inline std::mutex &reg_mu() {
  static std::mutex m;
  return m;
}
inline std::vector<info> &registry() {
  static std::vector<info> r;
  return r;
}
inline size_t &default_depth() {
  static size_t d = 2;
  return d;
}
struct aborted {};
}  // namespace sim

#include <functional>

namespace hls {
template <typename T>
class stream {
 public:
  // a stream the graph does not name is a task's own (d_had's dataflow region): the C
  // simulation runs such a region's processes one after another, so its channels are
  // unbounded, as Vitis' C simulation has them; the graph's streams are named (set_name)
  // and bounded
  stream() : depth_(SIZE_MAX) {}
  explicit stream(const char *name) : depth_(sim::default_depth()) { set_name(name); }
  stream(const stream &) = delete;
  stream &operator=(const stream &) = delete;
  void set_name(const std::string &n, size_t depth = 0) {
    if (!depth && depth_ == SIZE_MAX) depth_ = sim::default_depth();
    name_ = n;
    if (depth) depth_ = depth;
    std::lock_guard<std::mutex> g(sim::reg_mu());
    sim::registry().push_back({n, [this] { return size(); }, depth_});
  }
  void set_depth(size_t d) { depth_ = d; }
  bool empty() const {
    bool e;
    {
      std::lock_guard<std::mutex> g(m_);
      e = q_.empty();
    }
    if (e) {
      if (sim::abort_flag()) throw sim::aborted();
      std::this_thread::yield();
    }
    return e;
  }
  bool full() const {
    bool f;
    {
      std::lock_guard<std::mutex> g(m_);
      f = q_.size() >= depth_;
    }
    if (f) {
      if (sim::abort_flag()) throw sim::aborted();
      std::this_thread::yield();
    }
    return f;
  }
  size_t size() const {
    std::lock_guard<std::mutex> g(m_);
    return q_.size();
  }
  void write(const T &v) {
    std::unique_lock<std::mutex> l(m_);
    while (q_.size() >= depth_) {
      if (sim::abort_flag()) throw sim::aborted();
      cv_.wait_for(l, std::chrono::milliseconds(20));
    }
    q_.push_back(v);
    sim::ops()++;
    cv_.notify_all();
  }
  bool write_nb(const T &v) {
    {
      std::lock_guard<std::mutex> g(m_);
      if (q_.size() < depth_) {
        q_.push_back(v);
        sim::ops()++;
        cv_.notify_all();
        return true;
      }
    }
    std::this_thread::yield();
    return false;
  }
  T read() {
    std::unique_lock<std::mutex> l(m_);
    while (q_.empty()) {
      if (sim::abort_flag()) throw sim::aborted();
      cv_.wait_for(l, std::chrono::milliseconds(20));
    }
    T v = q_.front();
    q_.pop_front();
    sim::ops()++;
    cv_.notify_all();
    return v;
  }
  void read(T &v) { v = read(); }
  bool read_nb(T &v) {
    {
      std::lock_guard<std::mutex> g(m_);
      if (!q_.empty()) {
        v = q_.front();
        q_.pop_front();
        sim::ops()++;
        cv_.notify_all();
        return true;
      }
    }
    std::this_thread::yield();
    return false;
  }
  void operator>>(T &v) { v = read(); }
  void operator<<(const T &v) { write(v); }

 private:
  mutable std::mutex m_;
  std::condition_variable cv_;
  std::deque<T> q_;
  size_t depth_;
  std::string name_;
};
}  // namespace hls

namespace sim {
// Abort the run when no stream moved for `quiet_ms` while `busy()` says a task still runs.
inline void watchdog(std::function<bool()> busy, int quiet_ms) {
  uint64_t last = ops();
  auto since = std::chrono::steady_clock::now();
  while (busy()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const uint64_t now = ops();
    if (now != last) {
      last = now;
      since = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - since > std::chrono::milliseconds(quiet_ms)) {
      fprintf(stderr, "SIM DEADLOCK: no stream moved for %d ms; streams holding words:\n",
              quiet_ms);
      std::lock_guard<std::mutex> g(reg_mu());
      for (auto &i : registry()) {
        const size_t n = i.size();
        if (n) fprintf(stderr, "  %-14s %zu of %zu\n", i.name.c_str(), n, i.depth);
      }
      // a hang is a failure: the run ends here with no summary (check_sim.py: FAIL), not
      // with threads spinning on the abort flag (a review)
      fflush(stderr);
      std::_Exit(3);
    }
  }
}
}  // namespace sim
#endif
