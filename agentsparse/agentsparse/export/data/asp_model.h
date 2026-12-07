// asp_model.h: a small C++ class around a Verilated unit, written by `asp export cmodel`
// (agentsparse, docs/export.md). Apache-2.0, as the agentsparse package.
//
// The generated header <top>_ports.h defines the unit's description `asp_gen::Unit`:
//   using Top = V<top>;                       the Verilated model
//   static std::vector<asp::Port> ports(Top&) every port, by name
//   static constexpr const char* clock;       the clock input ("" when none)
//   static constexpr const char* reset;       the reset input ("" when none)
//   static constexpr int reset_active;        its active level (0: active low)
//
// asp::Model<asp_gen::Unit> m;
//   m.reset(16);                  reset held active for 16 clock cycles, then released
//   m.set("cfg_user", 1);         a port of up to 64 bits by name (wider: set_bytes)
//   m.get("done");                read a port of up to 64 bits (wider: get_bytes)
//   m.step();                     one clock cycle: agents drive, eval, sample, edge, commit
//   m.cycle();                    cycles stepped since construction
//
// Stream helpers (valid/ready, `<p>valid` `<p>ready` `<p>data` and optional `<p>last`),
// attached to the model so every step drives and samples them:
//   asp::Source<M> in(m, "in_");  in.push(bytes, n, last);    feeds beats in order
//   asp::Sink<M> out(m, "out_");  out.beats(), out.lasts();   collects every beat
//   asp::MemoryPort<M> mem(m, "req_", "rsp_");                  the memory-path read port:
//     mem.region(base, bytes, n);  requests (addr, beats, tag) answered in request order,
//     one beat per cycle after `latency` cycles, rsp_last on a request's last beat; a
//     request outside every region throws.
// Inputs are driven before the evaluation that precedes the clock edge and are never
// changed in response to an output of the same cycle, so the valid/ready contract holds
// (a source's valid never follows ready).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "verilated.h"

namespace asp {

enum Dir { In, Out, InOut };

// One port: its name, direction, width in bits and a reader/writer over little-endian
// bytes ((width + 7) / 8 of them; byte i holds bits 8i+7..8i).
struct Port {
  std::string name;
  Dir dir;
  int width;
  std::function<void(uint8_t*)> read;
  std::function<void(const uint8_t*)> write;
  int bytes() const { return (width + 7) / 8; }
};

namespace detail {
template <class T>
void load(const T& f, uint8_t* b, int n) {
  uint64_t v = static_cast<uint64_t>(f);
  for (int i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
}
template <class T>
void store(T& f, const uint8_t* b, int n, int width) {
  uint64_t v = 0;
  for (int i = 0; i < n && i < 8; ++i) v |= static_cast<uint64_t>(b[i]) << (8 * i);
  if (width < 64) v &= (uint64_t{1} << width) - 1;
  f = static_cast<T>(v);
}
template <std::size_t N>
void load(const VlWide<N>& f, uint8_t* b, int n) {
  for (int i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(f[i / 4] >> (8 * (i % 4)));
}
template <std::size_t N>
void store(VlWide<N>& f, const uint8_t* b, int n, int width) {
  for (std::size_t w = 0; w < N; ++w) {
    uint32_t word = 0;
    for (int k = 0; k < 4; ++k) {
      const int i = static_cast<int>(4 * w) + k;
      if (i < n) word |= static_cast<uint32_t>(b[i]) << (8 * k);
    }
    const int top = width - static_cast<int>(32 * w);
    if (top < 32 && top > 0) word &= (uint32_t{1} << top) - 1;
    if (top <= 0) word = 0;
    f[w] = word;
  }
}
}  // namespace detail

// A Port bound to a Verilated member (CData, SData, IData, QData or VlWide<N>).
template <class T>
Port port(const char* name, Dir dir, int width, T& field) {
  const int n = (width + 7) / 8;
  return Port{name, dir, width, [&field, n](uint8_t* b) { detail::load(field, b, n); },
              [&field, n, width](const uint8_t* b) { detail::store(field, b, n, width); }};
}

// Something that drives inputs and samples outputs every cycle (the stream helpers).
struct Agent {
  virtual ~Agent() = default;
  virtual void drive() = 0;   // set inputs from its state (before the evaluation)
  virtual void sample() = 0;  // read the handshakes (after it, before the edge)
  virtual void commit() = 0;  // update its state (after the edge)
};

template <class G>
class Model {
 public:
  using Top = typename G::Top;

  explicit Model(int argc = 0, char** argv = nullptr)
      : ctx_(new VerilatedContext), top_(new Top(ctx_.get())) {
    if (argc > 0) ctx_->commandArgs(argc, argv);
    for (auto& p : G::ports(*top_)) {
      index_[p.name] = ports_.size();
      ports_.push_back(p);
    }
    if (*G::clock) set(G::clock, 0);
    top_->eval();
  }
  ~Model() { top_->final(); }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Top& top() { return *top_; }
  VerilatedContext& context() { return *ctx_; }
  const std::vector<Port>& ports() const { return ports_; }
  bool has(const std::string& name) const { return index_.count(name) != 0; }
  const Port& port(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) throw std::out_of_range("asp::Model: no port " + name);
    return ports_[it->second];
  }
  int width(const std::string& name) const { return port(name).width; }

  uint64_t get(const std::string& name) const {
    const Port& p = port(name);
    if (p.width > 64) throw std::length_error("asp::Model: " + name + " is wider than 64 bits");
    uint8_t b[8] = {0};
    p.read(b);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[i]) << (8 * i);
    return v;
  }
  void set(const std::string& name, uint64_t v) {
    const Port& p = port(name);
    std::vector<uint8_t> b(p.bytes(), 0);
    for (int i = 0; i < p.bytes() && i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
    p.write(b.data());
  }
  std::vector<uint8_t> get_bytes(const std::string& name) const {
    const Port& p = port(name);
    std::vector<uint8_t> b(p.bytes(), 0);
    p.read(b.data());
    return b;
  }
  // the first n bytes (the rest of the port zero); n beyond the port's bytes is an error
  void set_bytes(const std::string& name, const uint8_t* src, std::size_t n) {
    const Port& p = port(name);
    if (n > static_cast<std::size_t>(p.bytes()))
      throw std::length_error("asp::Model: " + std::to_string(n) + " bytes for " + name);
    std::vector<uint8_t> b(p.bytes(), 0);
    std::memcpy(b.data(), src, n);
    p.write(b.data());
  }

  void eval() { top_->eval(); }
  void attach(Agent* a) { agents_.push_back(a); }

  // one clock cycle: agents drive, eval, agents sample, rising edge, falling edge, commit
  void step(int n = 1) {
    for (int k = 0; k < n; ++k) {
      for (Agent* a : agents_) a->drive();
      top_->eval();
      for (Agent* a : agents_) a->sample();
      if (*G::clock) {
        set(G::clock, 1);
        top_->eval();
        set(G::clock, 0);
        top_->eval();
      }
      ctx_->timeInc(1);
      ++cycle_;
      for (Agent* a : agents_) a->commit();
    }
  }
  // reset active for `cycles` cycles, then released (one more cycle); the agents keep
  // driving their idle values (no valid, ready as their pattern says)
  void reset(int cycles = 16) {
    if (!*G::reset) return;
    set(G::reset, G::reset_active);
    step(cycles);
    set(G::reset, G::reset_active ? 0 : 1);
    step(1);
  }
  uint64_t cycle() const { return cycle_; }

 private:
  std::unique_ptr<VerilatedContext> ctx_;
  std::unique_ptr<Top> top_;
  std::vector<Port> ports_;
  std::map<std::string, std::size_t> index_;
  std::vector<Agent*> agents_;
  uint64_t cycle_ = 0;
};

// Feeds beats on a valid/ready input stream, in order.
template <class M>
class Source : public Agent {
 public:
  Source(M& m, const std::string& prefix) : m_(m), p_(prefix) {
    bytes_ = m.port(p_ + "data").bytes();
    has_last_ = m.has(p_ + "last");
    m.attach(this);
  }
  // one beat of up to the data port's bytes (the rest zero)
  void push(const uint8_t* data, std::size_t n, bool last = false) {
    std::vector<uint8_t> b(bytes_, 0);
    std::memcpy(b.data(), data, n < b.size() ? n : b.size());
    q_.push_back({b, last});
  }
  // `n` bytes as whole beats, `last` on the final beat of every `frame_bytes`
  void push_frames(const uint8_t* data, std::size_t n, std::size_t frame_bytes) {
    for (std::size_t off = 0; off < n; off += bytes_) {
      const std::size_t left = n - off;
      const bool last = ((off + bytes_) % frame_bytes == 0) || left <= bytes_;
      push(data + off, left < bytes_ ? left : bytes_, last);
    }
  }
  bool idle() const { return q_.empty(); }
  uint64_t sent() const { return sent_; }
  void drive() override {
    m_.set(p_ + "valid", q_.empty() ? 0 : 1);
    if (!q_.empty()) {
      m_.set_bytes(p_ + "data", q_.front().data.data(), q_.front().data.size());
      if (has_last_) m_.set(p_ + "last", q_.front().last ? 1 : 0);
    }
  }
  void sample() override { fire_ = !q_.empty() && m_.get(p_ + "ready"); }
  void commit() override {
    if (fire_) {
      q_.pop_front();
      ++sent_;
    }
  }

 private:
  struct Beat {
    std::vector<uint8_t> data;
    bool last;
  };
  M& m_;
  std::string p_;
  std::size_t bytes_;
  bool has_last_;
  bool fire_ = false;
  uint64_t sent_ = 0;
  std::deque<Beat> q_;
};

// Collects every beat of a valid/ready output stream; ready follows `ready_pattern`
// (a function of the cycle; default: always ready).
template <class M>
class Sink : public Agent {
 public:
  Sink(M& m, const std::string& prefix) : m_(m), p_(prefix) {
    has_last_ = m.has(p_ + "last");
    m.attach(this);
  }
  std::function<bool(uint64_t)> ready_pattern = [](uint64_t) { return true; };
  const std::vector<std::vector<uint8_t>>& beats() const { return beats_; }
  const std::vector<bool>& lasts() const { return lasts_; }
  std::vector<uint8_t> bytes() const {
    std::vector<uint8_t> out;
    for (const auto& b : beats_) out.insert(out.end(), b.begin(), b.end());
    return out;
  }
  void drive() override {
    ready_ = ready_pattern(m_.cycle());
    m_.set(p_ + "ready", ready_ ? 1 : 0);
  }
  void sample() override {
    fire_ = ready_ && m_.get(p_ + "valid");
    if (fire_) {
      data_ = m_.get_bytes(p_ + "data");
      last_ = has_last_ && m_.get(p_ + "last");
    }
  }
  void commit() override {
    if (fire_) {
      beats_.push_back(data_);
      lasts_.push_back(last_);
    }
  }

 private:
  M& m_;
  std::string p_;
  bool has_last_;
  bool ready_ = true, fire_ = false, last_ = false;
  std::vector<uint8_t> data_;
  std::vector<std::vector<uint8_t>> beats_;
  std::vector<bool> lasts_;
};

// The memory-path read port (docs/contracts/harness.md, "memory-path"): requests
// `<q>valid/ready/addr/beats/tag`, responses `<r>valid/ready/data/tag/last`. Every
// request is answered in request order, one beat per cycle, `latency` cycles after it
// was accepted, from the regions given; a request outside them throws.
template <class M>
class MemoryPort : public Agent {
 public:
  MemoryPort(M& m, const std::string& req, const std::string& rsp, int latency = 8)
      : m_(m), q_(req), r_(rsp), latency_(latency) {
    beat_ = m.port(r_ + "data").bytes();
    m.attach(this);
  }
  void region(uint64_t base, const uint8_t* data, std::size_t n) {
    regions_.push_back({base, std::vector<uint8_t>(data, data + n)});
  }
  uint64_t requests() const { return requests_; }
  uint64_t beats_served() const { return served_; }
  bool idle() const { return pending_.empty(); }
  void drive() override {
    m_.set(q_ + "ready", 1);
    const bool v = !pending_.empty() && pending_.front().due <= m_.cycle();
    m_.set(r_ + "valid", v ? 1 : 0);
    if (v) {
      const Req& h = pending_.front();
      std::vector<uint8_t> b(beat_, 0);
      read(h.addr + static_cast<uint64_t>(h.sent) * beat_, b.data());
      m_.set_bytes(r_ + "data", b.data(), b.size());
      m_.set(r_ + "tag", h.tag);
      m_.set(r_ + "last", h.sent + 1 == h.beats ? 1 : 0);
    }
  }
  void sample() override {
    rsp_fire_ = !pending_.empty() && pending_.front().due <= m_.cycle() &&
                m_.get(r_ + "ready");
    req_fire_ = m_.get(q_ + "valid") != 0;
    if (req_fire_) {
      next_ = Req{m_.get(q_ + "addr"), static_cast<int>(m_.get(q_ + "beats")),
                  m_.get(q_ + "tag"), 0, m_.cycle() + latency_};
      if (next_.beats < 1)
        throw std::runtime_error("asp::MemoryPort: a request of 0 beats");
    }
  }
  void commit() override {
    if (rsp_fire_) {
      ++served_;
      if (++pending_.front().sent == pending_.front().beats) pending_.pop_front();
    }
    if (req_fire_) {
      pending_.push_back(next_);
      ++requests_;
    }
  }

 private:
  struct Req {
    uint64_t addr;
    int beats;
    uint64_t tag;
    int sent;
    uint64_t due;
  };
  struct Region {
    uint64_t base;
    std::vector<uint8_t> data;
  };
  void read(uint64_t addr, uint8_t* dst) const {
    for (const auto& r : regions_) {
      if (addr >= r.base && addr + beat_ <= r.base + r.data.size()) {
        std::memcpy(dst, r.data.data() + (addr - r.base), beat_);
        return;
      }
    }
    throw std::out_of_range("asp::MemoryPort: read at " + std::to_string(addr) +
                            " outside every region");
  }
  M& m_;
  std::string q_, r_;
  int latency_;
  std::size_t beat_;
  bool req_fire_ = false, rsp_fire_ = false;
  Req next_{};
  uint64_t requests_ = 0, served_ = 0;
  std::deque<Req> pending_;
  std::vector<Region> regions_;
};

}  // namespace asp
