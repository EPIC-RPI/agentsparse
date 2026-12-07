// Compatibility header between a study's portable HLS core and the HLS tool in use.
// Shipped with the agentsparse package (agentsparse/flow/data/hls/) and put on the include
// path by `asp regress`; never copied into a study (contract rule H3/H5).
//
// HLS_INT(W) / HLS_UINT(W): an integer of exactly W bits, two's complement, wrapping.
// Under Vitis these are ap_int / ap_uint (header-only templates; the RTL they produce is
// plain logic, not IP). Under plain g++ they are the exact-width classes of
// hls_compat_apint.h, bit-accurate with Vitis' own ap_int on the operations its tests
// cover (any width, non-power-of-two widths wrap as in hardware); `ap_int<W>` /
// `ap_uint<W>` are those classes too.
//
// hls::stream<T>: Vitis' stream under Vitis; under g++ a FIFO with the same read / write /
// empty / full / size / read_nb / write_nb and >> / << members. Reading an empty stream
// stops the program with a message (in hardware it would block forever; Vitis csim only
// warns and returns garbage).
//
// ap_axiu<D, U, TI, TD>: an AXI-stream transfer with its side channels (`last` among them)
// for an `axis` port: Vitis' own under Vitis, a plain struct under g++.
//
// hls::burst_maxi<T>: Vitis' manual-burst AXI master, the one way an HLS core gives a
// write its byte enables (WSTRB; a plain pointer writes whole beats). Vitis' own header
// (hls_burst_maxi.h) under Vitis; under g++ a model of it with the same members and
// rules: read_request(offset, len) then len read()s; write_request(offset, len) then len
// write(value, byte_enable_mask)s (bit b of the mask: byte b of the element written; all
// ones by default), then one write_response() per request. Offsets and lengths count
// elements of T from the pointer the port was made from; every copy of the port works on
// the same record (Vitis keys it by pointer: a port passed by value into a stage is the
// same port), and making a port from a pointer resets it. Misuse stops the program with
// a message (Vitis' model asserts): a read or write with no request open, a response with
// no request fully written, a read request overlapping a write not yet answered, a write
// request overlapping a read not yet done, a zero length.
//
// HLS_UNROLL() marks a loop whose bound is a compile-time constant tied to the datapath
// width: structure, not tuning, so it lives with the code. Tunable directives (pipeline II,
// partitioning, trip counts) live in the study's hw/hls/directives.tcl, keyed by name.
#ifndef HLS_COMPAT_H
#define HLS_COMPAT_H

#include <stdint.h>

#if defined(__VITIS_HLS__) || defined(__SYNTHESIS__)
#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_burst_maxi.h>
#include <hls_stream.h>
#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL() _Pragma("HLS unroll")
#else
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <list>
#include <map>
#include <string>
#include <type_traits>
#include <utility>

#include "hls_compat_apint.h"
#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL()

namespace hls {
template <typename T>
class stream {
 public:
  stream() {}
  explicit stream(const char *name) : name_(name) {}
  stream(const stream &) = delete;
  stream &operator=(const stream &) = delete;
  bool empty() const { return q_.empty(); }
  bool full() const { return false; }  // unbounded under g++
  size_t size() const { return q_.size(); }
  void write(const T &v) { q_.push_back(v); }
  bool write_nb(const T &v) {
    q_.push_back(v);
    return true;
  }
  T read() {
    if (q_.empty()) {
      fprintf(stderr, "hls::stream %s read while empty (in hardware: blocked forever)\n",
              name_.empty() ? "(unnamed)" : name_.c_str());
      exit(3);
    }
    T v = q_.front();
    q_.pop_front();
    return v;
  }
  void read(T &v) { v = read(); }
  bool read_nb(T &v) {
    if (q_.empty()) return false;
    v = read();
    return true;
  }
  void operator>>(T &v) { v = read(); }
  void operator<<(const T &v) { write(v); }

 private:
  std::deque<T> q_;
  std::string name_;
};

// bytes of an element of a burst_maxi: an ap type's width / 8, else sizeof
template <class T, class = void>
struct burst_maxi_bytes {
  enum { value = (int)sizeof(T) };
};
template <class T>
struct burst_maxi_bytes<T, typename std::enable_if<(T::width > 0)>::type> {
  enum { value = (T::width + 7) / 8 };
};

template <typename T>
class burst_maxi {
 public:
  enum { BYTES = burst_maxi_bytes<T>::value };
  typedef ap_int<BYTES> mask_t;  // as Vitis: ap_int<sizeof(T)> (bit b: byte b)

  burst_maxi(T *p) : ptr_(p) { rec() = Record(); }  // NOLINT: from a pointer, as Vitis'

  void read_request(size_t offset, unsigned len) {
    Record &r = rec();
    need(len > 0, "read request of length 0");
    for (const auto &w : r.write_q) need(!overlap(offset, len, w), "read request overlaps a write");
    for (const auto &w : r.resp_q) need(!overlap(offset, len, w), "read request overlaps a write not yet answered");
    r.read_q.push_back({offset, len});
  }
  T read() {
    Record &r = rec();
    need(!r.read_q.empty(), "read without a read request");
    const auto req = r.read_q.front();
    T v = ptr_[req.first + r.read_disp++];
    if (r.read_disp == req.second) {
      r.read_disp = 0;
      r.read_q.pop_front();
    }
    return v;
  }
  void write_request(size_t offset, unsigned len) {
    Record &r = rec();
    need(len > 0, "write request of length 0");
    for (const auto &q : r.read_q) need(!overlap(offset, len, q), "write request overlaps a read not yet done");
    r.write_q.push_back({offset, len});
  }
  void write(const T &v, mask_t byte_enable_mask = -1) {
    Record &r = rec();
    need(!r.write_q.empty(), "write without a write request (or past its length)");
    const auto req = r.write_q.front();
    T &dst = ptr_[req.first + r.write_disp++];
    store(dst, v, byte_enable_mask);
    if (r.write_disp == req.second) {
      r.write_disp = 0;
      r.resp_q.push_back(req);
      r.write_q.pop_front();
    }
  }
  void write_response() {
    Record &r = rec();
    need(!r.resp_q.empty(), "write response with no request fully written");
    r.resp_q.pop_front();
  }

 private:
  typedef std::pair<size_t, unsigned> Req;
  struct Record {
    unsigned read_disp = 0, write_disp = 0;
    std::list<Req> read_q, write_q, resp_q;
  };
  T *ptr_;
  Record &rec() const {
    static std::map<const void *, Record> *m = new std::map<const void *, Record>();
    return (*m)[ptr_];
  }
  static bool overlap(size_t a, unsigned a_len, const Req &b) {
    return a <= b.first ? a + a_len > b.first : b.first + b.second > a;
  }
  static void need(bool ok, const char *what) {
    if (!ok) {
      fprintf(stderr, "hls::burst_maxi: %s\n", what);
      exit(3);
    }
  }
  template <class U>
  static typename std::enable_if<(U::width > 0)>::type store(U &dst, const U &v, mask_t m) {
    for (int b = 0; b < BYTES; b++)
      if (m[b]) dst.range(8 * b + 7, 8 * b) = v.range(8 * b + 7, 8 * b);
  }
  template <class U>
  static typename std::enable_if<std::is_arithmetic<U>::value>::type store(U &dst, const U &v,
                                                                          mask_t m) {
    for (int b = 0; b < BYTES; b++)
      if (m[b]) reinterpret_cast<char *>(&dst)[b] = reinterpret_cast<const char *>(&v)[b];
  }
};
}  // namespace hls

// One AXI-stream transfer with side channels (Vitis' ap_axiu): data, byte enables, last,
// user, id and dest (a side channel of width 0 is one unused bit here).
template <int D, int U, int TI, int TD>
struct ap_axiu {
  ap_uint<D> data;
  ap_uint<(D + 7) / 8> keep;
  ap_uint<(D + 7) / 8> strb;
  ap_uint<(U > 0 ? U : 1)> user;
  ap_uint<1> last;
  ap_uint<(TI > 0 ? TI : 1)> id;
  ap_uint<(TD > 0 ? TD : 1)> dest;
};
#endif

#endif
