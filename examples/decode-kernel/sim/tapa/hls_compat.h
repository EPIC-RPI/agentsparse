// hls_compat.h for the TAPA graph of the kernel (sim/tapa/): the integer types are Vitis'
// ap_int (as under Vitis), and hls::stream<T> is a proxy bound to one end of a TAPA
// channel (a tapa::istream or tapa::ostream handle), so the tasks' C++ cores written on
// hls::stream (dk-elem's, this study's dk_seq and glue, the stand-ins) run unchanged
// inside TAPA task wrappers (tasks.h). For TAPA's software simulation; a task's hardware
// form for tapacc needs its core on tapa streams (a framework limitation noted by the study).
#ifndef HLS_COMPAT_H
#define HLS_COMPAT_H
#include <stdint.h>

#include <functional>
#include <memory>

#include <ap_int.h>
#include <tapa.h>

#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL()

namespace hls {
template <typename T>
class stream {
 public:
  stream() {}
  stream(const stream &) = delete;
  stream &operator=(const stream &) = delete;
  stream(stream &&o) noexcept : i_(std::move(o.i_)), o_(std::move(o.o_)) {}
  void bind(tapa::istream<T> &i) { i_.reset(new tapa::istream<T>(i)); }
  void bind(tapa::istream<T> &&i) { i_.reset(new tapa::istream<T>(i)); }
  void bind(tapa::ostream<T> &o) { o_.reset(new tapa::ostream<T>(o)); }
  void bind(tapa::ostream<T> &&o) { o_.reset(new tapa::ostream<T>(o)); }
  T read() {
    const T v = i_->read();
    if (tap) tap(v);
    return v;
  }
  void read(T &v) { v = read(); }
  bool read_nb(T &v) {
    const bool ok = i_->try_read(v);
    if (ok && tap) tap(v);
    return ok;
  }
  // simulation only: called with every word read (the host's trace of dk_seq's done bus)
  std::function<void(const T &)> tap;
  bool empty() { return i_->empty(); }
  void write(const T &v) { o_->write(v); }
  bool write_nb(const T &v) { return o_->try_write(v); }
  bool full() { return o_->full(); }
  void operator>>(T &v) { v = read(); }
  void operator<<(const T &v) { write(v); }

 private:
  std::unique_ptr<tapa::istream<T>> i_;
  std::unique_ptr<tapa::ostream<T>> o_;
};
}  // namespace hls
#endif
