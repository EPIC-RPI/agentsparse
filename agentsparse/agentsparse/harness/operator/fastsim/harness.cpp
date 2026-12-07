// Compiled testbench of the operator kernel (op_krnl with its shell) for the runtime's
// `fastsim` backend: no Python in the cycle loop. It reproduces, cycle for cycle, what
// the cocotb testbench of the `sim` backend does (sim/test_op_krnl.py):
//   - three AXI ports, each on its own copy of the selected HBM memory model
//     (hwtools/sim.py::AxiReadMemory, every preset parameter, the bank and row model),
//     all on one shared memory image; the write side in order, as memory_path/sim/env.py
//     AxiMemory, by default ready every cycle with B one cycle after WLAST; with `write`
//     lines (WriteParams) AWREADY / WREADY drop at random, B comes b_latency (+ jitter)
//     cycles after WLAST and a burst's bytes reach memory only with its B; a beat never
//     written reads POISON, not zero;
//   - the model's random choices with Python's own generator (MT19937 seeded as
//     random.Random(seed), the same calls in the same order), so jitter, ID choice and
//     therefore every cycle count and counter equal the sim backend's;
//   - the AXI-Lite master of memory_path/sim/env.py with the same handshake timing, the
//     same register-write order (only the words that changed), the same STATUS polling
//     and read-back sequence;
//   - optionally (`monitor 1`, the checked mode) the protocol rules of lib/protocol.py
//     on the same signals the cocotb monitor watches: V1..V3 on every AXI channel of the
//     three masters and the AXI-Lite port and on the unit's in/out streams, R1..R4 on its
//     request/response port. A violation stops the run and is reported.
// Driven by fastsim/__init__.py through a spec file (one directive per line, see parse).
// Generated per build: fastsim_pins.h (port bindings for the build's widths).

#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "verilated.h"
#include "fastsim_pins.h"  // TOP, BEAT_WORDS, N_PORTS, N_ENG, bind_ports(), step_internal()
#ifdef FASTSIM_PROGRAM  // program mode (program.h): a kernel with the call sequencer
static bool program_parse(const std::string& key, std::istringstream& in);
#endif

// ---------------------------------------------------------------------------------------
// Python's random.Random (MT19937, CPython _randommodule.c): seeding from an int, random(),
// getrandbits(k <= 32), _randbelow (randint, choice).
struct PyRandom {
  uint32_t mt[624];
  int mti = 625;

  void init_genrand(uint32_t s) {
    mt[0] = s;
    for (mti = 1; mti < 624; mti++)
      mt[mti] = 1812433253u * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) + (uint32_t)mti;
  }
  void init_by_array(const uint32_t* key, size_t len) {
    init_genrand(19650218u);
    size_t i = 1, j = 0;
    for (size_t k = (624 > len ? 624 : len); k; k--) {
      mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
      i++, j++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
      if (j >= len) j = 0;
    }
    for (size_t k = 623; k; k--) {
      mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
      i++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;
    mti = 624;
  }
  void seed(uint64_t s) {  // random.Random(s) for a non-negative int s
    uint32_t key[2] = {(uint32_t)s, (uint32_t)(s >> 32)};
    init_by_array(key, key[1] ? 2 : 1);
  }
  uint32_t genrand() {
    static const uint32_t mag01[2] = {0u, 0x9908b0dfu};
    uint32_t y;
    if (mti >= 624) {
      int kk;
      for (kk = 0; kk < 624 - 397; kk++) {
        y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag01[y & 1u];
      }
      for (; kk < 623; kk++) {
        y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        mt[kk] = mt[kk + (397 - 624)] ^ (y >> 1) ^ mag01[y & 1u];
      }
      y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
      mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 1u];
      mti = 0;
    }
    y = mt[mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
  }
  double random() {
    uint32_t a = genrand() >> 5, b = genrand() >> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
  }
  uint32_t getrandbits(int k) { return genrand() >> (32 - k); }
  uint32_t randbelow(uint32_t n) {  // n >= 1
    int k = 0;
    for (uint32_t m = n; m; m >>= 1) k++;
    uint32_t r = getrandbits(k);
    while (r >= n) r = getrandbits(k);
    return r;
  }
};

// ---------------------------------------------------------------------------------------
[[noreturn]] static void fail(const std::string& msg);

// One memory image shared by every port (the cocotb test's `mem` dict: beat address ->
// bytes; a write maps a beat that was not mapped). Bytes nobody wrote (the rest of a beat
// a strobed write maps, a read-back range outside every image) read POISON: card memory
// is not zeroed (memory_path/sim/env.py POISON).
static constexpr uint8_t POISON = 0xA5;
struct Memory {
  static constexpr uint64_t PAGE = 4096;
  struct Page {
    uint8_t data[PAGE];
    std::vector<uint8_t> mapped;
  };
  int bb;
  std::unordered_map<uint64_t, std::unique_ptr<Page>> pages;
  explicit Memory(int beat_bytes) : bb(beat_bytes) {}

  Page* page(uint64_t idx, bool create) {
    auto it = pages.find(idx);
    if (it != pages.end()) return it->second.get();
    if (!create) return nullptr;
    auto p = std::make_unique<Page>();
    memset(p->data, 0, PAGE);
    p->mapped.assign(PAGE / bb, 0);
    Page* raw = p.get();
    pages.emplace(idx, std::move(p));
    return raw;
  }
  // a mapped beat's bytes, or nullptr
  const uint8_t* beat(uint64_t addr) {
    Page* p = page(addr / PAGE, false);
    if (!p || !p->mapped[(addr % PAGE) / bb]) return nullptr;
    return p->data + addr % PAGE;
  }
  void store(uint64_t addr, const uint8_t* src, size_t n) {  // n <= bb: zero-extended
    Page* p = page(addr / PAGE, true);
    uint8_t* d = p->data + addr % PAGE;
    memset(d, 0, bb);
    memcpy(d, src, n);
    p->mapped[(addr % PAGE) / bb] = 1;
  }
  // a write beat with byte enables (model/wr_port.py::store): byte i of the beat at
  // addr takes src[i] when bit i of strb is set; the other bytes of a beat never written
  // before read POISON
  void store_strb(uint64_t addr, const uint8_t* src, uint64_t strb) {
    Page* p = page(addr / PAGE, true);
    uint8_t* d = p->data + addr % PAGE;
    if (!p->mapped[(addr % PAGE) / bb]) memset(d, POISON, bb);
    for (int i = 0; i < bb; i++)
      if (i >= 64 || (strb >> i) & 1) d[i] = src[i];  // > 64 bytes: no strobes past 64
    p->mapped[(addr % PAGE) / bb] = 1;
  }
  void load_region(uint64_t addr, const std::vector<uint8_t>& blob) {
    if (addr % bb) fail("memory region not beat-aligned");
    for (size_t i = 0; i < blob.size(); i += bb)
      store(addr + i, blob.data() + i, std::min<size_t>(bb, blob.size() - i));
  }
};

// The behavioural HBM read model (hwtools/sim.py::AxiReadMemory), call for call.
struct MemParams {
  int beat_bytes = 32, latency = 100, jitter = 0;
  long max_outstanding = -1;  // -1: none
  double ar_ready_p = 1.0, r_offer_p = 1.0, interleave_p = 0.0;
  int max_burst_beats = 16, page_bytes = 4096;
  long row_bytes = -1;  // -1: none
  int row_hit_saving = 0;
  long bank_page_bytes = -1;  // -1: none (0 is "off" too)
  int banks = 16, bank_cycle = 0;
  double row_open = 0.0, dram_beat = 0.0;
  // what the master reaches ([lo, hi) address ranges; empty: everything): a read
  // outside is a bitstream that reads memory its master is not bound to (--bind)
  std::vector<std::pair<uint64_t, uint64_t>> reach;
};

// The write side's timing (memory_path/sim/env.py::AxiMemory `write`, draw for draw):
// off, AWREADY and WREADY are high every cycle and B comes the cycle after WLAST with the
// bytes written as the beats arrive (the model every earlier record ran on). On (any
// `write` line): AWREADY / WREADY high with probability aw_ready_p / w_ready_p, B
// b_latency + randbelow(b_jitter + 1) cycles after WLAST, in order, and a burst's bytes
// reach memory only when its B is taken (a read before that sees the old bytes). Each
// port draws from its own generator, re-seeded with each call's read model (when the
// test replaces it): seed * 1000003 + 500 + the read model's seed.
struct WriteParams {
  bool on = false;
  double aw_ready_p = 1.0, w_ready_p = 1.0;
  int b_latency = 1, b_jitter = 0;
  uint64_t seed = 0;
};

// A bank several masters read (hwtools/sim.py::SharedBank, call for call): a burst is
// served once it is ready and the bank is free, and holds the bank beat cycles per beat
// plus, when the bank last served another master, min(switch, turn_beat x beats) cycles,
// and floor cycles at least.
struct SharedBank {
  double beat = 0.0, sw = 0.0, turn_beat = 1e30, floor = 0.0, free = 0.0;
  int last = -1;
  double serve(int who, double ready, int beats) {
    double start = std::max(ready, free);
    bool turn = last >= 0 && last != who;
    double cost = beats * beat + (turn ? std::min(sw, turn_beat * beats) : 0.0);
    free = start + std::max(cost, floor);
    last = who;
    return start;
  }
};
struct ShareModel { double beat = 0.0, sw = 0.0, turn_beat = 1e30, floor = 0.0; };

struct ReadModel {
  struct Burst { uint64_t addr; int beats; int idx; double ready; };
  MemParams P;
  Memory* mem;
  PyRandom rng;
  std::vector<std::deque<Burst>> queues;
  long occupancy = 0;
  uint64_t cycle = 0;
  int cur_id = -1;
  bool arready_now = false;
  bool has_open_row = false;
  int64_t open_row = 0;
  std::unordered_map<int64_t, int64_t> bank_row;
  std::unordered_map<int64_t, double> bank_free;
  std::vector<std::pair<uint64_t, int>> ar_log;  // (addr, beats)
  bool log_ar = false;
  int eligible[64];
  std::shared_ptr<SharedBank> bank;  // a bank shared with other masters (or none)
  int who = 0;  // this master's index at that bank

  ReadModel(const MemParams& p, Memory* m, int n_ids, uint64_t seed, bool log)
      : P(p), mem(m), queues(n_ids), log_ar(log) {
    rng.seed(seed);
  }

  struct Out { bool arready, rvalid, rlast; int rid; const uint8_t* rdata; };

  Out begin_cycle() {
    bool at_cap = P.max_outstanding >= 0 && occupancy >= P.max_outstanding;
    arready_now = (!at_cap) && rng.random() < P.ar_ready_p;
    if (cur_id < 0) {
      int n = 0;
      for (size_t i = 0; i < queues.size(); i++)
        if (!queues[i].empty() && queues[i].front().ready <= (double)cycle) eligible[n++] = (int)i;
      if (n && rng.random() < P.r_offer_p) cur_id = eligible[rng.randbelow((uint32_t)n)];
    }
    if (cur_id >= 0) {
      Burst& b = queues[cur_id].front();
      const uint8_t* d = mem->beat(b.addr + (uint64_t)P.beat_bytes * b.idx);
      if (!d) fail("read of a beat unmapped since its request");
      return {arready_now, true, b.idx == b.beats - 1, cur_id, d};
    }
    return {arready_now, false, false, 0, nullptr};
  }

  void end_cycle(bool arvalid, int arid, uint64_t araddr, int arlen, bool rready) {
    if (arvalid && arready_now) accept_ar(arid, araddr, arlen + 1);
    if (cur_id >= 0 && rready) {
      Burst& b = queues[cur_id].front();
      b.idx++;
      if (b.idx == b.beats) {
        queues[cur_id].pop_front();
        occupancy--;
        cur_id = -1;
      } else if (rng.random() < P.interleave_p) {
        cur_id = -1;
      }
    }
    cycle++;
  }

  void accept_ar(int rid, uint64_t addr, int beats) {
    const int bpb = P.beat_bytes;
    char msg[160];
    if (addr % bpb) { snprintf(msg, sizeof msg, "unaligned AR addr %#" PRIx64, addr); fail(msg); }
    if (!P.reach.empty()) {
      bool ok = false;
      for (const auto& r : P.reach) ok = ok || (addr >= r.first && addr < r.second);
      if (!ok) {
        snprintf(msg, sizeof msg, "AR addr %#" PRIx64 " outside the memory this master "
                 "is bound to", addr);
        fail(msg);
      }
    }
    if (beats < 1 || beats > P.max_burst_beats) {
      snprintf(msg, sizeof msg, "burst len %d beats", beats); fail(msg);
    }
    if ((addr % P.page_bytes) + (uint64_t)beats * bpb > (uint64_t)P.page_bytes) {
      snprintf(msg, sizeof msg, "burst at %#" PRIx64 " len %d crosses a page", addr, beats);
      fail(msg);
    }
    for (int k = 0; k < beats; k++)
      if (!mem->beat(addr + (uint64_t)bpb * k)) {
        snprintf(msg, sizeof msg, "read of unmapped address %#" PRIx64, addr + (uint64_t)bpb * k);
        fail(msg);
      }
    if (rid < 0 || rid >= (int)queues.size()) {
      snprintf(msg, sizeof msg, "AR on unknown ID %d", rid); fail(msg);
    }
    double start = (double)cycle;
    if (P.bank_page_bytes > 0) start = open_banks(addr, (int64_t)beats * bpb);
    double ready = start + P.latency + (P.jitter ? (double)rng.randbelow(P.jitter + 1) : 0.0);
    if (P.row_bytes > 0) {
      int64_t row = (int64_t)(addr / (uint64_t)P.row_bytes);
      if (has_open_row && row == open_row) ready = std::max(start + 1, ready - P.row_hit_saving);
      open_row = row;
      has_open_row = true;
    }
    if (bank) ready = bank->serve(who, ready, beats);
    queues[rid].push_back({addr, beats, 0, ready});
    if (log_ar) ar_log.emplace_back(addr, beats);
    occupancy++;
  }

  double open_banks(uint64_t addr, int64_t nbytes) {
    const int64_t bp = P.bank_page_bytes, stripe = bp * P.banks;
    const int64_t a0 = (int64_t)addr;
    double start = (double)cycle;
    for (int64_t a = a0 - a0 % bp; a < a0 + nbytes; a += bp) {
      int64_t bank = (a / bp) % P.banks, row = a / stripe;
      auto it = bank_row.find(bank);
      if (it != bank_row.end() && it->second == row) continue;
      auto f = bank_free.find(bank);
      double t = std::max((double)cycle, f == bank_free.end() ? 0.0 : f->second);
      double busy = P.bank_cycle;
      if (P.row_open != 0.0) {
        int64_t n = (std::min(a0 + nbytes, a + bp) - std::max(a0, a)) / P.beat_bytes;
        busy = std::max(busy, P.row_open + (double)n * P.dram_beat);
      }
      bank_free[bank] = t + busy;
      bank_row[bank] = row;
      start = std::max(start, t);
    }
    return start;
  }
};

// ---------------------------------------------------------------------------------------
// Protocol rules (lib/protocol.py): StreamRule V1..V3, ReqRspRule R1..R4.
struct Violation { std::string rule; uint64_t cycle; std::string where, message; };
static std::vector<Violation> g_violations;

// A channel's payload fields, packed into 64-bit words (fixed storage: no allocation in
// the cycle loop).
struct Payload {
  static constexpr int MAX = 20;
  uint64_t w[MAX];
  int n = 0;
  Payload() {}
  Payload(std::initializer_list<uint64_t> l) { for (uint64_t v : l) push_back(v); }
  void push_back(uint64_t v) { if (n < MAX) w[n++] = v; }
  void append(const Payload& o) { for (int i = 0; i < o.n; i++) push_back(o.w[i]); }
  bool operator!=(const Payload& o) const {
    return n != o.n || memcmp(w, o.w, sizeof(uint64_t) * n) != 0;
  }
};
static std::string fmt_payload(const Payload& p) {
  std::string s = "(";
  for (int i = 0; i < p.n; i++) {
    char b[24];
    snprintf(b, sizeof b, "%s%#" PRIx64, i ? ", " : "", p.w[i]);
    s += b;
  }
  return s + ")";
}

struct StreamRule {
  std::string name;
  bool held = false;
  Payload held_payload;
  int held_last = -1;
  void reset() { held = false; }
  int step(uint64_t cyc, int valid, int ready, const Payload& payload, int last) {
    int n = 0;
    if (held) {
      if (!valid) {
        g_violations.push_back({"V1", cyc, name, "valid dropped without a transfer (offered, not taken)"});
        n++;
      } else {
        if (payload != held_payload) {
          g_violations.push_back({"V2", cyc, name, "payload changed while stalled: " +
                                  fmt_payload(held_payload) + " -> " + fmt_payload(payload)});
          n++;
        }
        if (last != held_last) {
          g_violations.push_back({"V3", cyc, name, "last changed while stalled: " +
                                  std::to_string(held_last) + " -> " + std::to_string(last)});
          n++;
        }
      }
    }
    if (valid && !ready) {
      held = true;
      held_payload = payload;
      held_last = last;
    } else {
      held = false;
    }
    return n;
  }
};

struct ReqRspRule {
  std::string name;
  int max_burst, page_bytes, beat_bytes;
  StreamRule req, rsp;
  std::unordered_map<int, std::deque<std::pair<int, int>>> outstanding;  // tag -> (beats, got)
  void init() { req.name = name + " req"; rsp.name = name + " rsp"; }
  void reset() { req.reset(); rsp.reset(); outstanding.clear(); }
  int step(uint64_t cyc, int req_valid, int req_ready, uint64_t req_addr, int req_beats,
           int req_tag, int rsp_valid, int rsp_ready, int rsp_tag, int rsp_last,
           const Payload& rsp_data) {
    int n = req.step(cyc, req_valid, req_ready, {req_addr, (uint64_t)req_beats, (uint64_t)req_tag}, -1);
    Payload rp = {(uint64_t)rsp_tag};
    rp.append(rsp_data);
    n += rsp.step(cyc, rsp_valid, rsp_ready, rp, rsp_last);
    if (rsp_valid && rsp_ready) {
      std::string where = name + " rsp tag " + std::to_string(rsp_tag);
      auto& q = outstanding[rsp_tag];
      if (q.empty()) {
        g_violations.push_back({"R1", cyc, where, "response with no request outstanding"});
        n++;
      } else {
        auto& head = q.front();
        head.second++;
        bool at_end = head.second == head.first;
        if ((bool)rsp_last != at_end) {
          g_violations.push_back({"R2", cyc, where, "rsp_last=" + std::to_string(rsp_last ? 1 : 0) +
                                  " on beat " + std::to_string(head.second) + " of a " +
                                  std::to_string(head.first) + "-beat request"});
          n++;
        }
        if (rsp_last || at_end) q.pop_front();
      }
    }
    if (req_valid && req_ready) {
      std::string where = name + " req tag " + std::to_string(req_tag);
      if (req_beats < 1 || req_beats > max_burst) {
        g_violations.push_back({"R3", cyc, where, "req_beats " + std::to_string(req_beats) +
                                " outside 1.." + std::to_string(max_burst)});
        n++;
      }
      if ((int64_t)(req_addr % page_bytes) + (int64_t)req_beats * beat_bytes > page_bytes) {
        char b[160];
        snprintf(b, sizeof b, "request at %#" PRIx64 " for %d beats crosses a %d-byte page",
                 req_addr, req_beats, page_bytes);
        g_violations.push_back({"R4", cyc, where, b});
        n++;
      }
      outstanding[req_tag].emplace_back(std::max(req_beats, 1), 0);
    }
    return n;
  }
};

// ---------------------------------------------------------------------------------------
static TOP* top = nullptr;
static uint64_t g_cycle = 0;  // clock edges since time 0
static std::string g_results_path;
static std::vector<std::string> g_result_rows;
static uint32_t g_geometry = 0;
static double g_loop_s = 0;
static uint64_t g_loop_cycles = 0;

static void write_results(bool ok, const std::string& error);

static std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += c;
  }
  return o;
}

[[noreturn]] static void fail(const std::string& msg) {
  fprintf(stderr, "fastsim: %s (cycle %" PRIu64 ")\n", msg.c_str(), g_cycle);
  write_results(false, msg);
  exit(1);
}

// AXI4 master pins of one port as seen from the memory (slave) side, bound in
// fastsim_pins.h for this build's widths.
struct AxiPort {
  const char* name;
  CData *arvalid, *arready, *arlen, *arid, *arsize, *arburst;
  QData* araddr;
  CData *rvalid, *rready, *rid, *rlast;
  uint32_t* rdata;
  CData *awvalid, *awready, *awlen, *awid, *awsize, *awburst;
  QData* awaddr;
  CData *wvalid, *wready, *wlast, *bvalid, *bready;
  uint32_t* wdata;
  uint64_t wstrb_get() const { return wstrb_fn(); }
  uint64_t (*wstrb_fn)();
};

// One AXI port's slave: the read model (replaced at each call, as the cocotb test does)
// and the in-order write side of memory_path/sim/env.py::AxiMemory.
struct PortDriver {
  AxiPort pin;
  Memory* mem;
  std::unique_ptr<ReadModel> core, retired;  // retired: last call's, alive until its cycle ends
  ReadModel* cur = nullptr;  // the core this cycle's begin_cycle used
  int state = 0;  // 0 held in reset, 1 one more edge, 2 running
  std::deque<std::pair<uint64_t, int>> pending;
  bool in_burst = false;
  uint64_t burst_addr = 0;
  int burst_left = 0;
  long b_owed = 0;
  bool b_offered = false;
  std::vector<std::pair<uint64_t, int>> aw_log;
  // the write timing when WriteParams.on (B queue: ready cycle and the burst's beats)
  const WriteParams* wp = nullptr;
  PyRandom wrng;
  bool aw_rdy = true, w_rdy = true;
  uint64_t wcycle = 0;
  struct Beat { uint64_t addr; std::vector<uint8_t> data; uint64_t strb; };
  struct Bresp { uint64_t ready; std::vector<Beat> beats; };
  std::deque<Bresp> bq;
  std::vector<Beat> open_beats;
  // what a master writes must lie in what it reaches (as accept_ar's check of reads)
  void check_reach(uint64_t addr, int beats) {
    const auto& reach = cur->P.reach;
    if (reach.empty()) return;
    for (const auto& r : reach)
      if (addr >= r.first && addr + (uint64_t)beats * mem->bb <= r.second) return;
    char m[160];
    snprintf(m, sizeof m, "AW addr %#" PRIx64 " (%d beats) outside the memory master %s "
             "is bound to", addr, beats, pin.name);
    fail(m);
  }

  void zero_outputs() {
    *pin.arready = 0; *pin.rvalid = 0; *pin.rlast = 0;
    *pin.awready = 0; *pin.wready = 0; *pin.bvalid = 0;
  }
  void p1() {
    if (state != 2) return;
    cur = core.get();
    ReadModel::Out o = cur->begin_cycle();
    *pin.arready = o.arready;
    *pin.rvalid = o.rvalid;
    if (o.rvalid) {
      memcpy(pin.rdata, o.rdata, mem->bb);
      *pin.rlast = o.rlast;
      *pin.rid = (CData)o.rid;
    }
    if (wp && wp->on) {
      aw_rdy = wp->aw_ready_p >= 1.0 || wrng.random() < wp->aw_ready_p;
      w_rdy = wp->w_ready_p >= 1.0 || wrng.random() < wp->w_ready_p;
      b_offered = !bq.empty() && bq.front().ready <= wcycle;
    } else {
      aw_rdy = w_rdy = true;
      b_offered = b_owed > 0;
    }
    *pin.awready = aw_rdy;
    *pin.wready = w_rdy;
    *pin.bvalid = b_offered;
  }
  void ro(int rst_n) {
    if (state == 0) { if (rst_n) state = 1; return; }
    if (state == 1) return;
    cur->end_cycle(*pin.arvalid, *pin.arid, *pin.araddr, *pin.arlen, *pin.rready);
    const int bpb = mem->bb;
    const bool timed = wp && wp->on;
    if (*pin.awvalid && aw_rdy) {
      uint64_t addr = *pin.awaddr;
      int beats = *pin.awlen + 1;
      if (addr % bpb || addr % cur->P.page_bytes + (uint64_t)beats * bpb > (uint64_t)cur->P.page_bytes) {
        char m[96];
        snprintf(m, sizeof m, "bad write burst at %#" PRIx64 ", %d beats", addr, beats);
        fail(m);
      }
      check_reach(addr, beats);
      pending.emplace_back(addr, beats);
      aw_log.emplace_back(addr, beats);
    }
    if (*pin.wvalid && w_rdy) {
      if (!in_burst) {
        if (pending.empty()) fail("W beat with no accepted AW");
        burst_addr = pending.front().first;
        burst_left = pending.front().second;
        pending.pop_front();
        in_burst = true;
      }
      const uint8_t* src = (const uint8_t*)pin.wdata;
      if (timed) open_beats.push_back({burst_addr, std::vector<uint8_t>(src, src + bpb),
                                       pin.wstrb_get()});
      else mem->store_strb(burst_addr, src, pin.wstrb_get());
      burst_addr += bpb;
      burst_left--;
      if (*pin.wlast) {
        if (burst_left != 0) fail("WLAST does not end the burst");
        in_burst = false;
        b_owed++;
        if (timed) {
          uint64_t ready = wcycle + (uint64_t)wp->b_latency +
                           (wp->b_jitter ? wrng.randbelow((uint32_t)wp->b_jitter + 1) : 0);
          bq.push_back({ready, std::move(open_beats)});
          open_beats.clear();
        }
      } else if (burst_left == 0) {
        fail("write burst longer than its AWLEN");
      }
    }
    if (b_offered && *pin.bready) {
      b_owed--;
      if (timed) {  // the burst's bytes reach memory with its B
        for (const auto& b : bq.front().beats) mem->store_strb(b.addr, b.data.data(), b.strb);
        bq.pop_front();
      }
    }
    if (timed) wcycle++;
  }
  void edge() { if (state == 1) state = 2; }
  // every accepted AW has all its beats and every burst its B taken
  bool settled() const { return pending.empty() && !in_burst && b_owed == 0; }
};

// AXI-Lite master (memory_path/sim/env.py::AxiLiteMaster): each operation's steps are
// split at its awaits; p1() runs right after a rising edge, ro() at ReadOnly.
struct LiteMaster {
  enum Kind { NONE, WRITE, READ };
  Kind kind = NONE;
  int phase = 0;
  bool aw_now = false, w_now = false, aw_done = false, w_done = false, got = false, fire = false;
  uint32_t data = 0;
  bool done = true;
  uint32_t result = 0;

  void start_write(uint32_t off, uint32_t value) {
    top->s_axi_control_awaddr = off;
    top->s_axi_control_wdata = value;
    top->s_axi_control_awvalid = 1;
    top->s_axi_control_wvalid = 1;
    aw_done = w_done = false;
    kind = WRITE; phase = 0; done = false;
  }
  void start_read(uint32_t off) {
    top->s_axi_control_araddr = off;
    top->s_axi_control_arvalid = 1;
    kind = READ; phase = 0; done = false;
  }
  void ro() {
    if (kind == WRITE) {
      if (phase == 0) {
        aw_now = top->s_axi_control_awvalid && top->s_axi_control_awready;
        w_now = top->s_axi_control_wvalid && top->s_axi_control_wready;
      } else {
        got = top->s_axi_control_bvalid;
      }
    } else if (kind == READ) {
      if (phase == 0) fire = top->s_axi_control_arready;
      else { got = top->s_axi_control_rvalid; if (got) data = top->s_axi_control_rdata; }
    }
  }
  void p1() {  // after the edge: what the coroutine does when it resumes
    if (kind == WRITE) {
      if (phase == 0) {
        if (aw_now) { aw_done = true; top->s_axi_control_awvalid = 0; }
        if (w_now) { w_done = true; top->s_axi_control_wvalid = 0; }
        if (aw_done && w_done) { top->s_axi_control_bready = 1; phase = 1; }
      } else if (got) {
        top->s_axi_control_bready = 0;
        kind = NONE; done = true;
      }
    } else if (kind == READ) {
      if (phase == 0) {
        if (fire) { top->s_axi_control_arvalid = 0; top->s_axi_control_rready = 1; phase = 1; }
      } else if (got) {
        top->s_axi_control_rready = 0;
        result = data;
        kind = NONE; done = true;
      }
    }
  }
};

// ---------------------------------------------------------------------------------------
struct CallSpec {
  uint64_t seed, out_base, out_bytes;
  std::string out_path;
  std::vector<std::pair<uint32_t, uint32_t>> regs;  // sorted by offset
  int64_t abort_after = -1;  // cycles after START: the host writes SOFT_RESET (-1: never)
  // resident ranges read back after the call (a unit that writes its memory): addr, bytes,
  // the file their bytes go to
  std::vector<std::tuple<uint64_t, uint64_t, std::string>> readback;
};

struct PortOverride { int port; std::string key, value; };
struct Spec {
  MemParams mp;
  std::vector<PortOverride> port_over;  // pmemory lines: a master's own read model
  std::vector<std::pair<int, std::pair<uint64_t, uint64_t>>> reach;  // preach lines
  std::vector<std::pair<int, int>> share;  // pshare lines: (port, bank group)
  std::unordered_map<int, ShareModel> share_model;  // gshare lines: bank group -> model
  MemParams port_mp[N_PORTS];  // mp, then that port's overrides (after parse)
  WriteParams wp;  // write lines: the write side's timing (off: the ideal slave)
  int n_ids = 4, beat_bytes = 32, max_burst = 16, page_bytes = 4096;
  bool monitor = false;
  int core_order = 1;  // 1: the test resumes before the port drivers after an edge
  uint64_t max_polls = 400000, max_cycles = 0;
  std::vector<std::pair<uint64_t, std::string>> images;
  std::vector<CallSpec> calls;
  uint32_t inject = 0;  // test hook: 1 = the res port's first beat on a wrong tag (R1)
  std::vector<uint32_t> counter_offsets;
  std::vector<std::string> counter_names;
  // read after ACTIVE, 64 bits each (an engine array's per-engine counters)
  std::vector<uint32_t> xcounter_offsets;
  std::vector<std::string> xcounter_names;
  uint32_t reg_status = 0x004, reg_ctrl = 0x000, reg_magic = 0x008, reg_geometry = 0x00C,
           reg_result = 0x010, reg_checksum = 0x120, reg_active = 0x128,
           reg_soft_reset = 0x018;
  uint32_t magic_value = 0x4F505332;
};
static Spec S;

static long to_long(const std::string& v) { return v == "none" ? -1 : std::stol(v); }

static void set_mem(MemParams& m, const std::string& k, const std::string& v) {
  if (k == "beat_bytes") m.beat_bytes = std::stoi(v);
  else if (k == "latency") m.latency = std::stoi(v);
  else if (k == "jitter") m.jitter = std::stoi(v);
  else if (k == "max_outstanding") m.max_outstanding = to_long(v);
  else if (k == "ar_ready_p") m.ar_ready_p = std::stod(v);
  else if (k == "r_offer_p") m.r_offer_p = std::stod(v);
  else if (k == "interleave_p") m.interleave_p = std::stod(v);
  else if (k == "max_burst_beats") m.max_burst_beats = std::stoi(v);
  else if (k == "page_bytes") m.page_bytes = std::stoi(v);
  else if (k == "row_bytes") m.row_bytes = to_long(v);
  else if (k == "row_hit_saving") m.row_hit_saving = std::stoi(v);
  else if (k == "bank_page_bytes") m.bank_page_bytes = to_long(v);
  else if (k == "banks") m.banks = std::stoi(v);
  else if (k == "bank_cycle") m.bank_cycle = std::stoi(v);
  else if (k == "row_open") m.row_open = std::stod(v);
  else if (k == "dram_beat") m.dram_beat = std::stod(v);
  else fail("unknown memory parameter " + k);
}

static void parse(const char* path) {
  std::ifstream f(path);
  if (!f) fail(std::string("cannot read spec ") + path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream in(line);
    std::string key;
    if (!(in >> key) || key[0] == '#') continue;
    if (key == "memory" || key == "pmemory") {  // [p]memory [<port>] <param> <value>
      std::string k, v;
      int port = -1;
      if (key == "pmemory") in >> port;  // one master's own model (a DDR-bound master)
      in >> k >> v;
      if (port >= 0) { S.port_over.push_back({port, k, v}); continue; }
      set_mem(S.mp, k, v);
    } else if (key == "n_ids") in >> S.n_ids;
    else if (key == "beat_bytes") in >> S.beat_bytes;
    else if (key == "max_burst") in >> S.max_burst;
    else if (key == "page_bytes") in >> S.page_bytes;
    else if (key == "monitor") { int m; in >> m; S.monitor = m != 0; }
    else if (key == "core_order") in >> S.core_order;
    else if (key == "max_polls") in >> S.max_polls;
    else if (key == "max_cycles") in >> S.max_cycles;
    else if (key == "inject") in >> S.inject;
    else if (key == "magic") in >> S.magic_value;
    else if (key == "counter") {  // counter <name> <offset>
      std::string n; uint32_t off; in >> n >> off;
      S.counter_names.push_back(n); S.counter_offsets.push_back(off);
    } else if (key == "xcounter") {  // xcounter <name> <offset>: read after ACTIVE
      std::string n; uint32_t off; in >> n >> off;
      S.xcounter_names.push_back(n); S.xcounter_offsets.push_back(off);
    } else if (key == "active") in >> S.reg_active;
    else if (key == "checksum") in >> S.reg_checksum;
    else if (key == "image") {  // image <addr> <path>
      uint64_t a; std::string p; in >> a >> p; S.images.emplace_back(a, p);
    } else if (key == "call") {  // call <seed> <out_base> <out_bytes> <out_path> <n> (off val)*
      CallSpec c; size_t n;
      in >> c.seed >> c.out_base >> c.out_bytes >> c.out_path >> n;
      for (size_t i = 0; i < n; i++) { uint32_t o, v; in >> o >> v; c.regs.emplace_back(o, v); }
      S.calls.push_back(c);
    } else if (key == "abort") {  // abort <cycles>: the last call is aborted (soft reset)
      if (S.calls.empty()) fail("abort before any call");
      in >> S.calls.back().abort_after;
    } else if (key == "pshare") {  // pshare <port> <bank>: masters sharing one bank
      int port, group; in >> port >> group;
      S.share.emplace_back(port, group);
    } else if (key == "gshare") {  // gshare <group> <beat> <switch> <turn_beat> <floor>
      int group; ShareModel m;  // (memory_plan.share_model of that group's bank)
      in >> group >> m.beat >> m.sw >> m.turn_beat >> m.floor;
      S.share_model[group] = m;
    } else if (key == "readback") {  // readback <addr> <bytes> <path>: after the last call
      if (S.calls.empty()) fail("readback before any call");
      uint64_t a, n; std::string p; in >> a >> n >> p;
      S.calls.back().readback.emplace_back(a, n, p);
    } else if (key == "soft_reset_reg") in >> S.reg_soft_reset;
    else if (key == "preach") {  // preach <port> <lo> <hi>: a range the master reaches
      int port; uint64_t lo, hi;
      in >> port >> lo >> hi;
      S.reach.push_back({port, {lo, hi}});
    }
    else if (key == "write") {  // write <param> <value>: the write side's timing
      std::string k, v;
      in >> k >> v;
      S.wp.on = true;
      if (k == "aw_ready_p") S.wp.aw_ready_p = std::stod(v);
      else if (k == "w_ready_p") S.wp.w_ready_p = std::stod(v);
      else if (k == "b_latency") S.wp.b_latency = std::stoi(v);
      else if (k == "b_jitter") S.wp.b_jitter = std::stoi(v);
      else if (k == "seed") S.wp.seed = std::stoull(v);
      else fail("unknown write parameter " + k);
    }
    else if (key == "results") in >> g_results_path;
#ifdef FASTSIM_PROGRAM
    else if (program_parse(key, in)) continue;
#endif
    else fail("unknown spec directive " + key);
  }
  for (int k = 0; k < N_PORTS; k++) S.port_mp[k] = S.mp;
  for (const auto& o : S.port_over) {
    if (o.port >= N_PORTS) fail("pmemory: no master " + std::to_string(o.port));
    set_mem(S.port_mp[o.port], o.key, o.value);
  }
  for (const auto& r : S.reach) {
    if (r.first >= N_PORTS) fail("preach: no master " + std::to_string(r.first));
    S.port_mp[r.first].reach.push_back(r.second);
  }
}

static std::vector<uint8_t> slurp(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) fail("cannot read image " + p);
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> v(n);
  if (n && fread(v.data(), 1, n, f) != (size_t)n) fail("short read " + p);
  fclose(f);
  return v;
}

// ---------------------------------------------------------------------------------------
static std::unique_ptr<Memory> g_mem;
static PortDriver g_port[N_PORTS];  // m_axi_in, _res, _out, then any engine masters
static LiteMaster g_lite;

// checked mode: the cocotb monitor's rules on the same signals
struct Checker {
  std::vector<StreamRule> rules;  // per channel, in a fixed order
  ReqRspRule rr;
  std::vector<ReqRspRule> err;  // an engine array's request/response ports, one per engine
  std::vector<StreamRule> erules;  // an engine array's in and out streams, two per engine
  uint64_t cycle = 0;
  bool attached = false;
  void attach() {
    const char* chans[5] = {"ar", "r", "aw", "w", "b"};
    for (int i = 0; i < N_PORTS; i++)
      for (auto c : chans) {
        StreamRule r;
        r.name = std::string("op_krnl.m_axi_") + g_port[i].pin.name + "_" + c;
        rules.push_back(r);
      }
    const char* lite[5] = {"aw", "w", "b", "ar", "r"};
    for (auto c : lite) { StreamRule r; r.name = std::string("op_krnl.s_axi_control_") + c; rules.push_back(r); }
    StreamRule in, out;
    in.name = "op_krnl.in"; out.name = "op_krnl.out";
    rules.push_back(in); rules.push_back(out);
    rr.name = "op_krnl"; rr.max_burst = S.max_burst; rr.page_bytes = S.page_bytes;
    rr.beat_bytes = S.beat_bytes; rr.init();
    for (int k = 0; k < N_ENG; k++) {
      ReqRspRule e = rr;
      e.name = "op_krnl.e" + std::to_string(k);
      e.init();
      err.push_back(e);
      StreamRule ein, eout;  // as the cocotb test attaches the rules to every engine's ports
      ein.name = "op_krnl.e" + std::to_string(k) + ".in";
      eout.name = "op_krnl.e" + std::to_string(k) + ".out";
      erules.push_back(ein);
      erules.push_back(eout);
    }
    attached = true;
  }
  static Payload wide(const uint32_t* w, int words) {
    Payload p;
    p.n = (words + 1) / 2;
    for (int i = 0; i < p.n; i++) p.w[i] = 0;
    for (int i = 0; i < words; i++) p.w[i / 2] |= (uint64_t)w[i] << (32 * (i % 2));
    return p;
  }
  void sample() {
    if (!attached) return;
    cycle++;
    if (!top->ap_rst_n) {
      for (auto& r : rules) r.reset();
      rr.reset();
      for (auto& e : err) e.reset();
      for (auto& e : erules) e.reset();
      return;
    }
    int n = 0, k = 0;
    const int W = BEAT_WORDS;
    for (int i = 0; i < N_PORTS; i++) {
      const AxiPort& a = g_port[i].pin;
      Payload d;
      n += rules[k++].step(cycle, *a.arvalid, *a.arready,
                           {*a.araddr, *a.arlen, *a.arid, *a.arsize, *a.arburst}, -1);
      d = wide(a.rdata, W); d.push_back(*a.rid);
      n += rules[k++].step(cycle, *a.rvalid, *a.rready, d, *a.rlast);
      n += rules[k++].step(cycle, *a.awvalid, *a.awready,
                           {*a.awaddr, *a.awlen, *a.awid, *a.awsize, *a.awburst}, -1);
      d = wide(a.wdata, W); d.push_back(a.wstrb_get());
      n += rules[k++].step(cycle, *a.wvalid, *a.wready, d, *a.wlast);
      n += rules[k++].step(cycle, *a.bvalid, *a.bready, {}, -1);
    }
    n += rules[k++].step(cycle, top->s_axi_control_awvalid, top->s_axi_control_awready,
                         {top->s_axi_control_awaddr}, -1);
    n += rules[k++].step(cycle, top->s_axi_control_wvalid, top->s_axi_control_wready,
                         {top->s_axi_control_wdata, top->s_axi_control_wstrb}, -1);
    n += rules[k++].step(cycle, top->s_axi_control_bvalid, top->s_axi_control_bready,
                         {top->s_axi_control_bresp}, -1);
    n += rules[k++].step(cycle, top->s_axi_control_arvalid, top->s_axi_control_arready,
                         {top->s_axi_control_araddr}, -1);
    n += rules[k++].step(cycle, top->s_axi_control_rvalid, top->s_axi_control_rready,
                         {top->s_axi_control_rdata, top->s_axi_control_rresp}, -1);
    n += step_internal(k);
    n += step_engines();
    if (n) {
      const Violation& v = g_violations[g_violations.size() - n];
      char b[64];
      snprintf(b, sizeof b, "%s cycle %" PRIu64 " ", v.rule.c_str(), v.cycle);
      std::string msg = "ProtocolError: ";
      for (size_t i = g_violations.size() - n; i < g_violations.size(); i++) {
        const Violation& x = g_violations[i];
        char c[64];
        snprintf(c, sizeof c, "%s cycle %" PRIu64 " ", x.rule.c_str(), x.cycle);
        if (i != g_violations.size() - n) msg += "; ";
        msg += c + x.where + ": " + x.message;
      }
      (void)b;
      fail(msg);
    }
  }
  int step_internal(int k);  // the unit's streams and req/rsp port (fastsim_pins.h)
  int step_engines();  // an engine array's own streams (fastsim_pins.h)
};
static Checker g_check;

// Per-frame timeline of one call (fastsim_pins.h::probe_frames feeds it every cycle):
// for each output frame, the cycle its last beat left (from the unit's start), the
// resident requests, requested beats and delivered beats up to then, and the cycle the
// matching input frame's last beat was taken. Observation only: no signal is driven.
struct FrameLog {
  uint64_t t0 = 0, reqs = 0, req_beats = 0, rsp_beats = 0;
  std::deque<uint64_t> ins;
  std::vector<std::array<uint64_t, 5>> rows;
  void clear() { t0 = reqs = req_beats = rsp_beats = 0; ins.clear(); rows.clear(); }
  void begin(uint64_t c) { clear(); t0 = c; }
  void req(uint64_t beats) { reqs++; req_beats += beats; }
  void rsp() { rsp_beats++; }
  void in_end(uint64_t c) { ins.push_back(c - t0); }
  void out_end(uint64_t c) {
    uint64_t in = ins.empty() ? 0 : ins.front();
    if (!ins.empty()) ins.pop_front();
    rows.push_back({c - t0, reqs, req_beats, rsp_beats, in});
  }
};
static FrameLog g_frames;

#define FASTSIM_CHECKER_IMPL
#include "fastsim_pins.h"

// one clock cycle: the testbench's actions after the previous edge, the settled values
// (ReadOnly), the next rising edge
static void (*g_seq_p1)() = nullptr;
static bool g_inject_armed = false;

// sim/test_op_krnl.py::_quiet_after_reset, in every run (checked or not): the unit's input
// streams (in_valid, rsp_valid) are idle on the first two edges after the shell's rst_n
// rises: a unit bridging its rst_n to vendored cells is held in reset one edge longer, and
// a transfer then would be lost (harness/reset.py). State: 0 until rst_n is seen low, 1
// until it is seen high, 2 and 3 the two edges checked, 4 done.
static int g_quiet = 0;
static void quiet_after_reset() {
  if (g_quiet >= 4) return;
  int rst = 0, in_valid = 0, rsp_valid = 0;
  quiet_nets(&rst, &in_valid, &rsp_valid);
  if (g_quiet == 0 && rst) return;
  if (g_quiet == 0) g_quiet = 1;
  if (g_quiet == 1 && !rst) return;
  if (g_quiet == 1) g_quiet = 2;
  if (in_valid || rsp_valid) {
    char m[160];
    snprintf(m, sizeof m, "a unit input is valid on the edge after the reset release "
             "(edge %d of 2 after rst_n rose: in_valid=%d, rsp_valid=%d)", g_quiet - 1,
             in_valid, rsp_valid);
    fail(m);
  }
  g_quiet++;
}

static void tick() {
  if (S.core_order == 0) {
    for (auto& p : g_port) p.p1();
    g_lite.p1();
    if (g_seq_p1) g_seq_p1();
  } else {
    g_lite.p1();
    if (g_seq_p1) g_seq_p1();
    for (auto& p : g_port) p.p1();
  }
  if (g_inject_armed && *g_port[1].pin.rvalid) {
    *g_port[1].pin.rid ^= 1;  // test hook: one resident-port beat on a tag never requested
    g_inject_armed = false;
  }
  top->ap_clk = 0;
  top->eval();
  const int rst = top->ap_rst_n;
  for (auto& p : g_port) p.ro(rst);
  g_lite.ro();
  quiet_after_reset();
  if (S.monitor) g_check.sample();
  probe_frames(g_frames);
  top->ap_clk = 1;
  top->eval();
  for (auto& p : g_port) p.edge();
  g_cycle++;
}

// ---------------------------------------------------------------------------------------
// The test sequence (sim/test_op_krnl.py::run_spec and _call) as a state machine that
// starts the next register operation whenever the master is idle.
struct Sequencer {
  enum St { MAGIC, GEOMETRY, CALL_REGS, CALL_STATUS0, CALL_START, CALL_ABORT, CALL_POLL,
            CALL_COUNTERS,
            CALL_RESULT, CALL_CHECKSUM, NEXT_CALL, FINISHED };
  St st = MAGIC;
  int issued = 0;  // ops issued in the current state
  size_t call = 0, reg_i = 0, cnt_i = 0;
  std::unordered_map<uint32_t, uint32_t> prev;
  uint32_t calls0 = 0, status = 0;
  uint64_t polls = 0, start_cycle = 0, call_start_edge = 0, start_edge = 0;
  std::vector<uint64_t> counters;
  uint64_t active = 0, checksum = 0, lo = 0;
  std::vector<uint64_t> xcounters;
  uint32_t result = 0;
  int half = 0;
  std::chrono::steady_clock::time_point t_call;

  void read64_step(uint32_t off) {  // two reads: low, high
    if (half == 0) g_lite.start_read(off);
    else g_lite.start_read(off + 4);
  }

  // a fresh bank per call for each group of masters sharing one (as the cocotb test)
  static void attach_banks() {
    std::unordered_map<int, std::shared_ptr<SharedBank>> banks;
    for (const auto& [port, group] : S.share) {
      if (port >= N_PORTS) fail("pshare: no master " + std::to_string(port));
      auto& b = banks[group];
      if (!b) {
        auto it = S.share_model.find(group);
        if (it == S.share_model.end()) fail("pshare: no gshare line for its bank");
        b = std::make_shared<SharedBank>();
        b->beat = it->second.beat; b->sw = it->second.sw;
        b->turn_beat = it->second.turn_beat; b->floor = it->second.floor;
      }
      g_port[port].core->bank = b;
      g_port[port].core->who = port;
    }
  }
  void begin_call() {
    const CallSpec& c = S.calls[call];
    for (int k = 0; k < N_PORTS; k++) {  // logged: the resident port and engine masters
      g_port[k].retired = std::move(g_port[k].core);
      g_port[k].core = std::make_unique<ReadModel>(S.port_mp[k], g_mem.get(), S.n_ids,
                                                   c.seed * N_PORTS + k, k == 1 || k >= 3);
      g_port[k].wrng.seed(S.wp.seed * 1000003 + 500 + c.seed * N_PORTS + k);
    }
    attach_banks();
    reg_i = 0;
    st = CALL_REGS;
    t_call = std::chrono::steady_clock::now();
    call_start_edge = g_cycle;
    g_frames.clear();
  }

  // the ports whose writes are not settled, each with its state ("" when all are)
  static std::string unsettled() {
    std::string out;
    for (int i = 0; i < N_PORTS; i++) {
      if (g_port[i].settled()) continue;
      char m[192];
      snprintf(m, sizeof m, "%sport %s's writes unsettled: %zu AW without beats, %s, %ld B owed",
               out.empty() ? "" : "; ", g_port[i].pin.name, g_port[i].pending.size(),
               g_port[i].in_burst ? "a burst short of beats" : "no burst open",
               g_port[i].b_owed);
      out += m;
    }
    return out;
  }
  // a hung call's message: what the write side still waits for
  static std::string write_state() {
    std::string w = unsettled();
    return w.empty() ? "; every port's writes settled" : "; " + w;
  }

  // called in P1 while the master is idle; returns true when it started an operation
  bool next() {
    for (;;) {
      switch (st) {
        case MAGIC:
          if (!issued) { g_lite.start_read(S.reg_magic); issued = 1; return true; }
          if (g_lite.result != S.magic_value) {
            char m[64]; snprintf(m, sizeof m, "MAGIC %#x", g_lite.result); fail(m);
          }
          st = GEOMETRY; issued = 0; continue;
        case GEOMETRY:
          if (!issued) { g_lite.start_read(S.reg_geometry); issued = 1; return true; }
          g_geometry = g_lite.result;
          issued = 0;
          if (S.calls.empty()) { st = FINISHED; continue; }
          call = 0; begin_call(); continue;
        case CALL_REGS: {
          const CallSpec& c = S.calls[call];
          while (reg_i < c.regs.size()) {
            auto [off, val] = c.regs[reg_i++];
            auto it = prev.find(off);
            if (it == prev.end() || it->second != val) {
              prev[off] = val;
              g_lite.start_write(off, val);
              return true;
            }
          }
          st = CALL_STATUS0; issued = 0; continue;
        }
        case CALL_STATUS0:
          if (!issued) { g_lite.start_read(S.reg_status); issued = 1; return true; }
          calls0 = g_lite.result >> 16;
          start_cycle = g_port[0].core->cycle;
          st = CALL_START; issued = 0; continue;
        case CALL_START:
          if (!issued) { g_lite.start_write(S.reg_ctrl, 1); issued = 1; return true; }
          start_edge = g_cycle;
          st = S.calls[call].abort_after >= 0 ? CALL_ABORT : CALL_POLL;
          issued = 0; polls = 0; continue;
        case CALL_ABORT:  // the host gives up on the call (as the cocotb test's abort_after)
          if (!issued) {
            if (g_cycle - start_edge < (uint64_t)S.calls[call].abort_after) return false;
            g_lite.start_write(S.reg_soft_reset, 1); issued = 1; return true;
          }
          st = CALL_POLL; issued = 0; continue;
        case CALL_POLL:
          if (issued) {
            status = g_lite.result;
            if ((status >> 16) == ((calls0 + 1) & 0xFFFF) && !(status & 1)) {
              // every call, aborted or not, ends with its writes settled: STATUS idle
              // while a write is in flight lets the host read memory the call is still
              // writing
              std::string w = unsettled();
              if (!w.empty())
                fail(std::string(S.calls[call].abort_after >= 0 ? "aborted" : "a") +
                     " call ended with " + w);
              st = CALL_COUNTERS; issued = 0; cnt_i = 0; half = 0; counters.clear();
              xcounters.clear();
              continue;
            }
          }
          if (S.max_polls && polls >= S.max_polls) {
            char m[96];
            snprintf(m, sizeof m, "call did not finish within %" PRIu64 " polls: STATUS %#x", S.max_polls, status);
            fail(m + write_state());
          }
          if (S.max_cycles && g_cycle - call_start_edge > S.max_cycles) {
            char m[96];
            snprintf(m, sizeof m, "call did not finish within %" PRIu64 " cycles: STATUS %#x", S.max_cycles, status);
            fail(m + write_state());
          }
          polls++;
          g_lite.start_read(S.reg_status); issued = 1; return true;
        case CALL_COUNTERS: {
          // counters (read64 each), then ACTIVE: the cocotb test's order
          size_t n = S.counter_offsets.size();
          if (issued) {
            if (half == 0) { lo = g_lite.result; half = 1; }
            else {
              uint64_t v = lo | ((uint64_t)g_lite.result << 32);
              half = 0;
              if (cnt_i < n) counters.push_back(v);
              else if (cnt_i == n) active = v;
              else xcounters.push_back(v);
              cnt_i++;
            }
          }
          if (cnt_i <= n + S.xcounter_offsets.size()) {
            read64_step(cnt_i < n ? S.counter_offsets[cnt_i]
                        : cnt_i == n ? S.reg_active : S.xcounter_offsets[cnt_i - n - 1]);
            issued = 1; return true;
          }
          st = CALL_RESULT; issued = 0; continue;
        }
        case CALL_RESULT:
          if (!issued) { g_lite.start_read(S.reg_result); issued = 1; return true; }
          result = g_lite.result;
          st = CALL_CHECKSUM; issued = 0; half = 0; continue;
        case CALL_CHECKSUM:
          if (issued) {
            if (half == 0) { lo = g_lite.result; half = 1; }
            else { checksum = lo | ((uint64_t)g_lite.result << 32); half = 2; }
          }
          if (half < 2) { read64_step(S.reg_checksum); issued = 1; return true; }
          finish_call();
          issued = 0;
          call++;
          if (call < S.calls.size()) { begin_call(); continue; }
          st = FINISHED; continue;
        case NEXT_CALL:
        case FINISHED:
          return false;
      }
    }
  }

  void finish_call() {
    const CallSpec& c = S.calls[call];
    const int bb = S.beat_bytes;
    uint64_t n = std::min<uint64_t>(c.out_bytes, result);
    std::vector<uint8_t> written;
    written.reserve(n + bb);
    for (uint64_t i = 0; i < n; i += bb) {
      const uint8_t* d = g_mem->beat(c.out_base + i);
      if (d) written.insert(written.end(), d, d + bb);
      else written.insert(written.end(), bb, 0);
    }
    FILE* f = fopen(c.out_path.c_str(), "wb");
    if (!f) fail("cannot write " + c.out_path);
    if (!written.empty()) fwrite(written.data(), 1, written.size(), f);
    fclose(f);
    for (const auto& [ra, rn, rp] : c.readback) {  // bytes nobody wrote read POISON
      std::vector<uint8_t> rb(rn, POISON);
      for (uint64_t i = 0; i < rn; i++) {
        uint64_t a = ra + i;
        const uint8_t* d = g_mem->beat(a - a % bb);
        if (d) rb[i] = d[a % bb];
      }
      FILE* g = fopen(rp.c_str(), "wb");
      if (!g) fail("cannot write " + rp);
      if (rn) fwrite(rb.data(), 1, rn, g);
      fclose(g);
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_call).count();
    std::ostringstream o;
    o << "{\"counters\": {";
    for (size_t i = 0; i < counters.size(); i++)
      o << (i ? ", " : "") << "\"" << S.counter_names[i] << "\": " << counters[i];
    o << ", \"res_active_cycles\": " << active;
    for (size_t i = 0; i < xcounters.size(); i++)
      o << ", \"" << S.xcounter_names[i] << "\": " << xcounters[i];
    o << "}, \"result\": " << result
      << ", \"checksum\": " << checksum << ", \"status\": " << status
      << ", \"aborted\": " << (c.abort_after >= 0 ? "true" : "false")
      << ", \"written\": \"" << json_escape(c.out_path) << "\""
      << ", \"readback\": [";
    for (size_t i = 0; i < c.readback.size(); i++)
      o << (i ? ", " : "") << "\"" << json_escape(std::get<2>(c.readback[i])) << "\"";
    o << "]"
      << ", \"sim_cycles\": " << (g_port[0].core->cycle - start_cycle)
      << ", \"edges\": " << (g_cycle - call_start_edge) << ", \"wall_s\": " << wall
      << ", \"polls\": " << polls << ", \"frames\": [";
    for (size_t i = 0; i < g_frames.rows.size(); i++) {
      const auto& f = g_frames.rows[i];
      o << (i ? ", " : "") << "[" << f[0] << ", " << f[1] << ", " << f[2] << ", " << f[3]
        << ", " << f[4] << "]";
    }
    o << "], \"ar_res\": [";
    const auto& log = g_port[1].core->ar_log;
    for (size_t i = 0; i < log.size(); i++)
      o << (i ? ", " : "") << "[" << log[i].first << ", " << log[i].second << "]";
    o << "], \"ar_ports\": [";
    for (int k = 3; k < N_PORTS; k++) {  // engine masters' read bursts
      const auto& lg = g_port[k].core->ar_log;
      o << (k > 3 ? ", " : "") << "[";
      for (size_t i = 0; i < lg.size(); i++)
        o << (i ? ", " : "") << "[" << lg[i].first << ", " << lg[i].second << "]";
      o << "]";
    }
    o << "]}";
    g_result_rows.push_back(o.str());
    g_loop_cycles += g_cycle - call_start_edge;
  }
};
static Sequencer g_seq;
#ifdef FASTSIM_PROGRAM
#include "program.h"
#endif

static void seq_p1() {
  if (!g_lite.done) return;
  g_seq.next();
}

static void write_results(bool ok, const std::string& error) {
  if (g_results_path.empty()) return;
  FILE* f = fopen(g_results_path.c_str(), "w");
  if (!f) return;
  fprintf(f, "{\"ok\": %s, \"error\": \"%s\", \"geometry\": %u, \"cycles\": %" PRIu64
             ", \"call_cycles\": %" PRIu64 ", \"loop_s\": %.6f, \"monitor\": %s, \"violations\": %zu, \"results\": [",
          ok ? "true" : "false", json_escape(error).c_str(), g_geometry, g_cycle, g_loop_cycles,
          g_loop_s, S.monitor ? "true" : "false", g_violations.size());
  for (size_t i = 0; i < g_result_rows.size(); i++)
    fprintf(f, "%s%s", i ? ",\n" : "\n", g_result_rows[i].c_str());
  fprintf(f, "]}\n");
  fclose(f);
}

static void rng_selftest(uint64_t seed) {
  PyRandom r;
  r.seed(seed);
  for (int i = 0; i < 3; i++) printf("%.17g\n", r.random());
  for (int i = 0; i < 3; i++) printf("%u\n", r.randbelow(9));
  for (int i = 0; i < 3; i++) printf("%u\n", r.randbelow(3));
}

int main(int argc, char** argv) {
  if (argc >= 3 && !strcmp(argv[1], "--rng")) { rng_selftest(strtoull(argv[2], 0, 0)); return 0; }
  if (argc < 2) { fprintf(stderr, "usage: %s SPEC [+verilator+...]\n", argv[0]); return 2; }
  Verilated::commandArgs(argc, argv);
  parse(argv[1]);
  g_mem = std::make_unique<Memory>(S.beat_bytes);
  for (auto& [addr, path] : S.images) g_mem->load_region(addr, slurp(path));

  top = new TOP;
  bind_ports(g_port);
  for (int k = 0; k < N_PORTS; k++) {
    g_port[k].mem = g_mem.get();
    g_port[k].core = std::make_unique<ReadModel>(S.port_mp[k], g_mem.get(), S.n_ids, (uint64_t)k, false);
    g_port[k].wp = &S.wp;
    g_port[k].wrng.seed(S.wp.seed * 1000003 + 500 + (uint64_t)k);
    g_port[k].zero_outputs();
  }
  top->s_axi_control_awvalid = 0; top->s_axi_control_wvalid = 0;
  top->s_axi_control_bready = 0; top->s_axi_control_arvalid = 0;
  top->s_axi_control_rready = 0; top->s_axi_control_wstrb = 0xF;
  top->ap_rst_n = 0;
  top->ap_clk = 0;
  // Live assertions (property files, vendored cells) are off through the reset ticks in
  // every build: before the shell's reset synchronizer has filled, the random initial
  // state can show a unit a reset level and a release that are not the kernel's reset,
  // and a property armed by them would check unreset state;
  // vendored cells' rst_ni is a synchronizer flop too (flow: asp_sim_assert_ctl).
  Verilated::assertOn(false);
  top->eval();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 4; i++) tick();
  top->ap_rst_n = 1;
  for (int i = 0; i < 4; i++) tick();
  Verilated::assertOn(true);
  if (S.monitor) g_check.attach();
  g_inject_armed = S.inject == 1;
  g_seq_p1 = seq_p1;
#ifdef FASTSIM_PROGRAM
  if (g_prog.on) {  // the whole program instead of the call sequence
    g_seq_p1 = prog_p1;
    Sequencer::attach_banks();  // shared DDR banks: one bank model for the whole program
    program_main();
    g_seq.st = Sequencer::FINISHED;
  }
#endif
  while (g_seq.st != Sequencer::FINISHED) tick();
  g_loop_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  top->final();
  write_results(true, "");
  delete top;
  return 0;
}
