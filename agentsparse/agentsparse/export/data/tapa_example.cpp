// tapa_example.cpp: the example harness `asp export cmodel --wrap tapa` builds for an
// operator unit inside its TAPA wrapper (agentsparse, docs/export.md). Apache-2.0, as the
// agentsparse package.
//
// usage: V<task> DIR    (DIR as for op_example.cpp: call.txt, in.bin, mem<k>.bin,
//                        expected.bin; call.txt may add `seed S`, `calls N` (the same call
//                        N times back to back, default 1) and `eot 1` (a closing producer:
//                        one end-of-transfer token after each call's input words, queued
//                        with them in even calls and only after the call's ap_done in odd
//                        ones, so a next call finds it at the head of the FIFO))
// The wrapper's FIFO ports meet FIFO models, as the TAPA design's streams would be:
//   in   a FIFO of depth 4 filled from in.bin (one word per beat: data | last), with
//        random empty spells;
//   out  a FIFO of depth 2 drained one word a cycle, with random full spells;
//   req  a FIFO of depth 4 read by a memory task model: one word a cycle; each request
//        (addr | beats | tag) is answered `latency` to 2 x `latency` cycles later with
//        `beats` response words (data | tag | last) in request order, from the regions;
//        the end-of-call word (eoc set) ends a call's requests. req has random full
//        spells, and one more from a call's last output word until ap_done or 16 cycles,
//        so the end-of-call word meets a full FIFO;
//   rsp  a FIFO of depth 4 the memory task fills.
// Every FIFO checks its protocol: a read when it is empty or a write when it is full is
// an error (exit 2); so is a read of the input FIFO while the task is idle (8 cycles
// before the first ap_start, 0 to 3 between calls, the next call's words queued meanwhile)
// and any write to out or req between ap_done and the next ap_start. ap_ctrl_hs: ap_start
// held until ap_ready, then the run until ap_done; ap_idle before ap_done is an error. The
// scalars change to other values once a call is accepted (a wrapper must have taken them).
// After each call: its end-of-call word followed its requests and its output words; at the
// end every request was answered and nothing came after the last end-of-call word.
// Writes DIR/out.bin (the data of every output word) and prints one result line; exit 0
// when out.bin equals expected.bin once per call (or there is none), 1 when it differs, 2
// on a bad setup or a protocol error, 3 when a call did not finish within max_cycles.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "asp_model.h"
#include "asp_ports.h"
#include "tapa_layout.h"

using M = asp::Model<asp_gen::Unit>;
using Word = std::vector<uint8_t>;
namespace L = asp_tapa;

static std::vector<uint8_t> slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static uint64_t bits(const Word& w, int lo, int n) {
  uint64_t v = 0;
  for (int i = 0; i < n; ++i) {
    const int b = lo + i;
    if ((w[b / 8] >> (b % 8)) & 1) v |= uint64_t{1} << i;
  }
  return v;
}

static void put(Word& w, int lo, int n, uint64_t v) {
  for (int i = 0; i < n; ++i) {
    const int b = lo + i;
    const uint8_t m = uint8_t(1u << (b % 8));
    w[b / 8] = ((v >> i) & 1) ? uint8_t(w[b / 8] | m) : uint8_t(w[b / 8] & ~m);
  }
}

struct Rng {
  uint64_t s;
  uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(s >> 33);
  }
};

// A FIFO the wrapper reads (a TAPA istream): <name>_s_dout/_s_empty_n/_s_read and the
// peek side, which the wrapper must leave unread.
class ReadFifo : public asp::Agent {
 public:
  ReadFifo(M& m, const std::string& name, std::size_t depth)
      : m_(m), n_(name), depth_(depth), bytes_(m.port(name + "_s_dout").bytes()) {
    m.attach(this);
  }
  std::size_t bytes() const { return bytes_; }
  bool full() const { return q_.size() >= depth_; }
  bool empty() const { return q_.empty(); }
  void push(const Word& w) { q_.push_back(w); }
  uint64_t reads() const { return reads_; }
  void drive() override {
    const Word w = q_.empty() ? Word(bytes_, 0) : q_.front();
    m_.set(n_ + "_s_empty_n", q_.empty() ? 0 : 1);
    m_.set_bytes(n_ + "_s_dout", w.data(), w.size());
    m_.set(n_ + "_peek_empty_n", q_.empty() ? 0 : 1);
    m_.set_bytes(n_ + "_peek_dout", w.data(), w.size());
  }
  void sample() override {
    rd_ = m_.get(n_ + "_s_read") != 0;
    if (rd_ && q_.empty()) throw std::runtime_error("FIFO " + n_ + ": read while empty");
    if (m_.get(n_ + "_peek_read")) throw std::runtime_error("FIFO " + n_ + ": peek read");
  }
  void commit() override {
    if (rd_) {
      q_.pop_front();
      ++reads_;
    }
  }

 private:
  M& m_;
  std::string n_;
  std::size_t depth_, bytes_;
  bool rd_ = false;
  uint64_t reads_ = 0;
  std::deque<Word> q_;
};

// A FIFO the wrapper writes (a TAPA ostream): <name>_s_din/_s_full_n/_s_write; `room`
// says per cycle whether its consumer side lets it take a word (random full spells). The
// wrapper never closes an ostream: a word with the end-of-transfer bit `eot` set is an
// error.
class WriteFifo : public asp::Agent {
 public:
  WriteFifo(M& m, const std::string& name, std::size_t depth, int eot)
      : m_(m), n_(name), depth_(depth), bytes_(m.port(name + "_s_din").bytes()), eot_(eot) {
    m.attach(this);
  }
  std::function<bool()> room = [] { return true; };
  bool empty() const { return q_.empty(); }
  Word pop() {
    Word w = q_.front();
    q_.pop_front();
    return w;
  }
  void drive() override {
    full_ = q_.size() >= depth_ || !room();
    m_.set(n_ + "_s_full_n", full_ ? 0 : 1);
    const Word w = q_.empty() ? Word(bytes_, 0) : q_.front();
    m_.set_bytes(n_ + "_peek", w.data(), w.size());
  }
  void sample() override {
    wr_ = m_.get(n_ + "_s_write") != 0;
    if (wr_ && full_) throw std::runtime_error("FIFO " + n_ + ": write while full");
    if (wr_) {
      w_ = m_.get_bytes(n_ + "_s_din");
      if ((w_[eot_ / 8] >> (eot_ % 8)) & 1)
        throw std::runtime_error("FIFO " + n_ + ": a word with the end-of-transfer bit set");
    }
  }
  void commit() override {
    if (wr_) {
      q_.push_back(w_);
      ++writes_;
    }
  }
  uint64_t writes() const { return writes_; }

 private:
  M& m_;
  std::string n_;
  std::size_t depth_, bytes_;
  int eot_;
  uint64_t writes_ = 0;
  bool full_ = false, wr_ = false;
  Word w_;
  std::deque<Word> q_;
};

// ap_ctrl_hs: ap_start held until ap_ready is seen; ap_done seen once a call.
class Control : public asp::Agent {
 public:
  explicit Control(M& m) : m_(m) { m.attach(this); }
  bool start = false, accepted = false, done = false;
  uint64_t started = 0, finished = 0;
  void drive() override { m_.set("ap_start", start ? 1 : 0); }
  void sample() override {
    ready_ = start && m_.get("ap_ready");
    done_ = m_.get("ap_done") != 0;
  }
  void commit() override {
    if (ready_) {
      start = false;
      accepted = true;
      started = m_.cycle();
    }
    if (done_) {
      if (done) throw std::runtime_error("ap_done twice for one start");
      done = true;
      finished = m_.cycle();
    }
  }

 private:
  M& m_;
  bool ready_ = false, done_ = false;
};

struct Region {
  uint64_t base;
  std::vector<uint8_t> data;
};

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " DIR (call.txt, in.bin, expected.bin)\n";
    return 2;
  }
  const std::string dir = argv[1];
  try {
    M m(argc, argv);
    int latency = 8;
    uint64_t max_cycles = 50000000, cfg_user = 0, cfg_frames = 0, frame_bytes = 0, seed = 1;
    int calls = 1, eot = 0;
    std::vector<uint64_t> base(L::N_OPND, 0), nbytes(L::N_OPND, 0);
    std::vector<Region> regions;
    std::ifstream call(dir + "/call.txt");
    if (!call) throw std::runtime_error("no " + dir + "/call.txt");
    for (std::string line; std::getline(call, line);) {
      std::istringstream s(line);
      std::string key;
      s >> key;
      if (key.empty() || key[0] == '#') continue;
      if (key == "cfg_user") s >> cfg_user;
      else if (key == "cfg_frames") s >> cfg_frames;
      else if (key == "frame_bytes") s >> frame_bytes;
      else if (key == "latency") s >> latency;
      else if (key == "max_cycles") s >> max_cycles;
      else if (key == "seed") s >> seed;
      else if (key == "calls") s >> calls;
      else if (key == "eot") s >> eot;
      else if (key == "opnd") {
        int k;
        uint64_t b, n;
        s >> k >> b >> n;
        if (k < 0 || k >= L::N_OPND) throw std::runtime_error("operand entry out of range");
        base[k] = b;
        nbytes[k] = n;
      } else if (key == "region") {
        uint64_t b;
        std::string file;
        s >> b >> file;
        regions.push_back({b, slurp(dir + "/" + file)});
      } else {
        throw std::runtime_error("call.txt: unknown setting " + key);
      }
    }
    if (frame_bytes == 0) throw std::runtime_error("call.txt: no frame_bytes");
    if (calls < 1) throw std::runtime_error("call.txt: calls must be at least 1");
    const std::size_t beat = L::BEAT_W / 8;
    Rng rng{seed};
    ReadFifo in(m, L::IN, 4), rsp(m, L::RSP, 4);
    WriteFifo out(m, L::OUT, 2, L::OUT_EOT), req(m, L::REQ, 4, L::REQ_EOT);
    out.room = [&rng] { return rng.next() % 4 != 0; };
    bool close_spell = false;  // req held full from a call's last output word
    req.room = [&] { return !close_spell && rng.next() % 4 != 0; };
    Control ctl(m);
    auto scalars = [&](bool real) {  // the call's scalars, or others once it is accepted
      const uint64_t x = real ? 0 : 0x5A5A5A5A5A5A5A5AULL;
      m.set("cfg_user", cfg_user ^ (x & 0xFFFFFFFFULL));
      m.set("cfg_frames", cfg_frames ^ (x & 0xFFFFULL));
      for (int k = 0; k < L::N_OPND; ++k) {
        m.set("cfg_opnd_base_" + std::to_string(k), base[k] ^ x);
        m.set("cfg_opnd_bytes_" + std::to_string(k), nbytes[k] ^ (x & 0xFFFFFFFFULL));
      }
    };
    scalars(true);
    m.reset(16);

    // one call's input words, `last` on the final beat of every frame (then, with `eot 1`
    // and `with_eot`, the end-of-transfer token of a closing producer)
    const std::vector<uint8_t> stream = slurp(dir + "/in.bin");
    std::ifstream exp(dir + "/expected.bin", std::ios::binary);
    const bool have_expected = bool(exp);
    const std::vector<uint8_t> want = have_expected ? slurp(dir + "/expected.bin")
                                                    : std::vector<uint8_t>{};
    const uint64_t out_words = (want.size() + beat - 1) / beat;  // a call's output words
    auto eot_token = [&] {
      Word w(in.bytes(), 0);
      put(w, L::IN_EOT, 1, 1);
      return w;
    };
    auto call_words = [&](bool with_eot) {
      std::deque<Word> feed;
      for (std::size_t off = 0; off < stream.size(); off += beat) {
        Word w(in.bytes(), 0);
        const std::size_t n = std::min(beat, stream.size() - off);
        std::copy(stream.begin() + long(off), stream.begin() + long(off + n), w.begin());
        const bool last = ((off + beat) % frame_bytes == 0) || stream.size() - off <= beat;
        put(w, L::IN_LAST, 1, last ? 1 : 0);
        feed.push_back(w);
      }
      if (eot && with_eot) feed.push_back(eot_token());
      return feed;
    };
    struct Pending {
      uint64_t addr;
      int beats;
      uint64_t tag;
      int sent;
      uint64_t due;
    };
    std::deque<Pending> pending;
    std::vector<uint8_t> got;
    uint64_t requests = 0, after_eoc = 0, eocs = 0, cycles = 0;
    auto read_mem = [&](uint64_t addr, Word& w) {
      for (const auto& r : regions) {
        if (addr >= r.base && addr + beat <= r.base + r.data.size()) {
          std::copy(r.data.begin() + long(addr - r.base),
                    r.data.begin() + long(addr - r.base + beat), w.begin());
          return;
        }
      }
      throw std::out_of_range("memory task: read at " + std::to_string(addr) +
                              " outside every region");
    };
    auto protocol = [&](const std::string& what) {
      std::printf("asp tapa example: protocol: %s\n", what.c_str());
      return 2;
    };
    auto tick = [&](std::deque<Word>& feed, bool feeding) {  // one cycle of the TAPA design
      if (feeding && !feed.empty() && !in.full() && rng.next() % 3 != 0) {
        in.push(feed.front());
        feed.pop_front();
      }
      m.step();
      if (!out.empty()) {
        const Word w = out.pop();
        got.insert(got.end(), w.begin(), w.begin() + long(beat));
      }
      if (!req.empty()) {  // the memory task takes one word a cycle
        const Word w = req.pop();
        if (bits(w, L::REQ_EOC, 1)) {
          ++eocs;
        } else {
          if (eocs == uint64_t(calls)) ++after_eoc;
          const int beats = int(bits(w, L::REQ_BEATS_LO, L::REQ_BEATS_W));
          if (beats < 1) throw std::runtime_error("memory task: a request of 0 beats");
          pending.push_back({bits(w, L::REQ_ADDR_LO, L::REQ_ADDR_W), beats,
                             bits(w, L::REQ_TAG_LO, L::REQ_TAG_W), 0,
                             m.cycle() + uint64_t(latency) + rng.next() % uint64_t(latency + 1)});
          ++requests;
        }
      }
      if (!pending.empty() && pending.front().due <= m.cycle() && !rsp.full()) {
        Pending& h = pending.front();
        Word w(rsp.bytes(), 0);
        read_mem(h.addr + uint64_t(h.sent) * beat, w);
        put(w, L::RSP_TAG_LO, L::REQ_TAG_W, h.tag);
        put(w, L::RSP_LAST, 1, h.sent + 1 == h.beats ? 1 : 0);
        rsp.push(w);
        if (++h.sent == h.beats) pending.pop_front();
      }
    };

    std::deque<Word> feed = call_words(true);
    for (int c = 0; c < calls; ++c) {
      // idle: the call's input words queue up; the wrapper must leave them unread and write
      // nothing (8 cycles before the first call, 0 to 3 between calls)
      const int idle = c == 0 ? 8 : int(rng.next() % 4);
      const uint64_t reads0 = in.reads(), ow0 = out.writes(), rw0 = req.writes();
      if (c == 0) {
        while (!feed.empty() && !in.full()) {
          in.push(feed.front());
          feed.pop_front();
        }
      }
      for (int k = 0; k < idle; ++k) tick(feed, true);
      if (in.reads() != reads0 || !m.get("ap_idle"))
        return protocol(std::to_string(in.reads() - reads0) + " input word(s) read before "
                        "ap_start of call " + std::to_string(c) +
                        (m.get("ap_idle") ? "" : ", ap_idle low"));
      if (out.writes() != ow0 || req.writes() != rw0)
        return protocol("out or req written between calls (before call " + std::to_string(c) +
                        ")");
      ctl.start = true;
      ctl.done = false;
      const uint64_t t0 = m.cycle(), close_at = (uint64_t(c) + 1) * out_words;
      uint64_t spell = 0;
      while (!ctl.done && m.cycle() - t0 < max_cycles) {
        if (ctl.accepted) scalars(false);  // taken with the call: others from now on
        close_spell = out_words && out.writes() >= close_at && spell < 16;
        spell += close_spell;
        tick(feed, true);
        if (ctl.accepted && !ctl.start && !ctl.done && m.get("ap_idle"))
          return protocol("ap_idle before ap_done in call " + std::to_string(c));
      }
      close_spell = false;
      ctl.accepted = false;
      scalars(true);
      if (!ctl.done) {
        std::printf("asp tapa example: no ap_done within %llu cycles in call %d (%zu output "
                    "bytes)\n", (unsigned long long)max_cycles, c, got.size());
        return 3;
      }
      cycles += ctl.finished - t0;
      if (have_expected && out.writes() != close_at)
        return protocol("call " + std::to_string(c) + ": " +
                        std::to_string(out.writes() - (close_at - out_words)) +
                        " output word(s) by ap_done, the golden has " +
                        std::to_string(out_words));
      for (const Word& w : feed)
        if (!bits(w, L::IN_EOT, 1))
          return protocol("input words of call " + std::to_string(c) + " left unread");
      if (eot && c % 2 == 1) feed.push_back(eot_token());  // closed after the call
      if (c + 1 < calls)  // the next call's words after what is still queued
        for (const Word& w : call_words((c + 1) % 2 == 0)) feed.push_back(w);
    }
    for (int k = 0; k < 8; ++k) {  // what the memory task still takes, and late writes
      const uint64_t ow0 = out.writes(), rw0 = req.writes();
      std::deque<Word> none;
      tick(none, false);
      if (out.writes() != ow0 || req.writes() != rw0)
        return protocol("out or req written after the last ap_done");
    }
    std::ofstream(dir + "/out.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(got.data()), std::streamsize(got.size()));
    std::string proto;
    if (eocs != uint64_t(calls))
      proto = std::to_string(eocs) + " end-of-call word(s) on " + std::string(L::REQ) +
              " for " + std::to_string(calls) + " call(s)";
    else if (after_eoc) proto = std::to_string(after_eoc) + " word(s) after the end-of-call word";
    else if (!pending.empty()) proto = "requests left unanswered";
    else if (!m.get("ap_idle")) proto = "ap_idle low after ap_done";
    else if ((!feed.empty() || !in.empty()) && !eot) proto = "input words left unread";
    if (!proto.empty()) return protocol(proto);
    const std::string per = calls > 1 ? " in " + std::to_string(calls) + " calls" : "";
    if (!have_expected) {
      std::printf("asp tapa example: done after %llu cycles%s, %zu output bytes, %llu "
                  "requests, end-of-call word last\n", (unsigned long long)cycles, per.c_str(),
                  got.size(), (unsigned long long)requests);
      return 0;
    }
    std::vector<uint8_t> all;
    for (int c = 0; c < calls; ++c) all.insert(all.end(), want.begin(), want.end());
    std::size_t diff = 0;
    while (diff < got.size() && diff < all.size() && got[diff] == all[diff]) ++diff;
    const bool equal = got.size() == all.size() && diff == got.size();
    std::printf("asp tapa example: done after %llu cycles%s, %zu output bytes, %llu requests, "
                "end-of-call word last, %s\n", (unsigned long long)cycles, per.c_str(),
                got.size(), (unsigned long long)requests,
                equal ? "equal to expected.bin"
                      : ("differs from expected.bin at byte " + std::to_string(diff) + " of " +
                         std::to_string(all.size())).c_str());
    return equal ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "asp tapa example: %s\n", e.what());
    return 2;
  }
}
