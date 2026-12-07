// Program mode of the fastsim testbench (harness.cpp, compiled with -DFASTSIM_PROGRAM for
// a kernel built with the call sequencer, harness/operator/fastsim/program.py): one
// simulation runs a whole program of calls on one memory image, in either of two modes:
//   - "seq": the host's register writes that load the program and START it (pwrite lines,
//     model/seq.py::program_writes, start_writes), then STATUS polls of the sequencer's
//     window until it halts, then its counters, trace and hashes read back;
//   - "host": the same calls driven from the testbench as the card runtime drives them
//     (runtime/card.py::_Card.run: the configuration words that changed, START, STATUS
//     polls until the call count advances and busy falls, RESULT), hcall lines.
// In both, the read models are created once (no per-call reseed: the calls share one
// memory model as on the card), every unit start and done and every configuration hash
// is time-stamped by fastsim_prog_pins.h::probe_program. Region k (the k-th executed
// call's output) is read when call k is over: at the start of call k + 1 (the host or the
// sequencer starts a call only after the last one ended, busy low), the last one after the
// program; so a later call that writes the same bytes does not hide what call k wrote.
// Every region is read once more at the end (final<k>). Observation only: the probes drive
// nothing.

#include <utility>

struct ProgLog {
  std::vector<uint64_t> starts, dones;              // edges of the unit's start and done
  std::vector<std::pair<uint64_t, uint32_t>> hashes;  // (edge, hash) at each new count
  uint32_t last_count = 0;
};
static ProgLog g_plog;
#include "fastsim_prog_pins.h"  // probe_program(ProgLog&): generated per build

struct HostCall {
  uint32_t expected = 0;
  std::vector<std::pair<uint32_t, uint32_t>> regs;
};
struct Region {
  uint64_t addr = 0, bytes = 0;
  std::string path, final_path;
};
struct Program {
  bool on = false, seq = true;
  std::vector<std::pair<uint32_t, uint32_t>> pwrites;  // seq mode: load and START
  std::vector<HostCall> hcalls;                        // host mode
  std::vector<Region> regions;
  std::vector<std::pair<std::string, uint32_t>> reads;  // after the run: name, offset
  uint32_t seq_status = 0xE04, trace_addr = 0xE34, trace_data = 0xE38, trace_count = 0xE3C;
  uint32_t caps = 0xE0C;  // [20:16] log2 trace entries: the trace wraps
  uint64_t max_polls = 0;
};
static Program g_prog;

static bool program_parse(const std::string& key, std::istringstream& in) {
  if (key == "program") {
    std::string mode;
    in >> mode;
    g_prog.on = true;
    g_prog.seq = mode == "seq";
    if (mode != "seq" && mode != "host") fail("program mode " + mode + ": seq or host");
  } else if (key == "pwrite") {
    uint32_t o, v;
    in >> o >> v;
    g_prog.pwrites.emplace_back(o, v);
  } else if (key == "hcall") {  // hcall <expected> <n> (off val)*
    HostCall c;
    size_t n;
    in >> c.expected >> n;
    for (size_t i = 0; i < n; i++) {
      uint32_t o, v;
      in >> o >> v;
      c.regs.emplace_back(o, v);
    }
    g_prog.hcalls.push_back(c);
  } else if (key == "region") {  // region <addr> <bytes> <path at the call> <path at the end>
    Region r;
    in >> r.addr >> r.bytes >> r.path >> r.final_path;
    g_prog.regions.push_back(r);
  } else if (key == "pread") {  // pread <name> <offset>: read once after the run
    std::string n;
    uint32_t o;
    in >> n >> o;
    g_prog.reads.emplace_back(n, o);
  } else if (key == "seqregs") {  // seqregs <status> <trace_addr> <trace_data> <trace_count>
    in >> g_prog.seq_status >> g_prog.trace_addr >> g_prog.trace_data >> g_prog.trace_count;
    uint32_t caps;
    if (in >> caps) g_prog.caps = caps;
  } else {
    return false;
  }
  return true;
}

// one register operation to completion. It is started from the testbench's slot in the
// cycle (tick's g_seq_p1, right after the master's own step), as the test sequence starts
// its operations, so the master's timing is the same as in every other fastsim run.
static bool g_pend = false, g_pend_write = false;
static uint32_t g_pend_off = 0, g_pend_value = 0;
static void prog_p1() {
  if (!g_pend || !g_lite.done) return;
  if (g_pend_write) g_lite.start_write(g_pend_off, g_pend_value);
  else g_lite.start_read(g_pend_off);
  g_pend = false;
}

static std::vector<uint8_t> read_region(const Region& r) {
  std::vector<uint8_t> out(r.bytes, 0);
  for (uint64_t i = 0; i < r.bytes; i += (uint64_t)S.beat_bytes) {
    const uint8_t* d = g_mem->beat(r.addr + i);
    if (d) memcpy(out.data() + i, d, std::min<uint64_t>(S.beat_bytes, r.bytes - i));
  }
  return out;
}

static void write_file(const std::string& path, const std::vector<uint8_t>& data) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) fail("cannot write " + path);
  if (!data.empty()) fwrite(data.data(), 1, data.size(), f);
  fclose(f);
}

// each executed call's output region as it stood when the call was over (header comment)
static std::vector<std::vector<uint8_t>> g_at_call;
static void snapshot_until(size_t n) {
  while (g_at_call.size() < std::min(n, g_prog.regions.size()))
    g_at_call.push_back(read_region(g_prog.regions[g_at_call.size()]));
}

static void prog_tick_probe() {
  tick();
  probe_program(g_plog);
  if (!g_plog.starts.empty()) snapshot_until(g_plog.starts.size() - 1);  // calls before this start
}

static uint32_t prog_op_probed(bool write, uint32_t off, uint32_t value = 0) {
  g_pend = true;
  g_pend_write = write;
  g_pend_off = off;
  g_pend_value = value;
  do prog_tick_probe();
  while (g_pend || !g_lite.done);
  return g_lite.result;
}

static void program_main() {
  const auto t0 = std::chrono::steady_clock::now();
  std::ostringstream res;
  const uint64_t edge0 = g_cycle;
  std::vector<uint32_t> trace;
  uint32_t trace_first = 0;  // the first kept entry's call (the trace keeps the last ones)
  std::vector<std::string> calls_json;
  uint64_t polls = 0;
  if (g_prog.seq) {
    for (const auto& [o, v] : g_prog.pwrites) prog_op_probed(true, o, v);
    uint32_t st = 0;
    for (;;) {  // until halted: busy low and done or error set (both cleared at START)
      st = prog_op_probed(false, g_prog.seq_status);
      polls++;
      if (!(st & 1) && (st & 6)) break;
      if (S.max_cycles && g_cycle - edge0 > S.max_cycles) fail("program did not halt");
    }
    const uint32_t n = prog_op_probed(false, g_prog.trace_count);
    const uint32_t size = 1u << ((prog_op_probed(false, g_prog.caps) >> 16) & 31);
    const uint32_t kept = n < size ? n : size;  // oldest first, from where the wrap left it
    trace_first = n - kept;
    prog_op_probed(true, g_prog.trace_addr, 4 * (trace_first % size));
    for (uint32_t i = 0; i < 4 * kept; i++) trace.push_back(prog_op_probed(false, g_prog.trace_data));
  } else {
    std::unordered_map<uint32_t, uint32_t> shadow;
    uint32_t seen = prog_op_probed(false, S.reg_status) >> 16;
    for (size_t k = 0; k < g_prog.hcalls.size(); k++) {
      const HostCall& c = g_prog.hcalls[k];
      const uint64_t e0 = g_cycle;
      for (const auto& [o, v] : c.regs) {
        auto it = shadow.find(o);
        if (it == shadow.end() || it->second != v) {
          shadow[o] = v;
          prog_op_probed(true, o, v);
        }
      }
      prog_op_probed(true, S.reg_ctrl, 1);
      const uint32_t want = (seen + 1) & 0xFFFF;
      uint32_t st = 0, p = 0;
      for (;;) {
        st = prog_op_probed(false, S.reg_status);
        p++;
        if ((st >> 16) == want && !(st & 1)) break;
        if (S.max_cycles && g_cycle - e0 > S.max_cycles) fail("call did not finish");
      }
      seen = want;
      const uint32_t result = prog_op_probed(false, S.reg_result);
      if (!(st & 8)) fail("FEED_IDLE low after call " + std::to_string(k));
      if (result != c.expected)
        fail("call " + std::to_string(k) + ": RESULT " + std::to_string(result) +
             ", expected " + std::to_string(c.expected));
      std::ostringstream o;
      o << "{\"status\": " << st << ", \"result\": " << result << ", \"polls\": " << p
        << ", \"edges\": " << (g_cycle - e0) << "}";
      calls_json.push_back(o.str());
      polls += p;
    }
  }
  std::vector<std::pair<std::string, uint32_t>> got;
  for (const auto& [n, o] : g_prog.reads) got.emplace_back(n, prog_op_probed(false, o));
  for (int i = 0; i < 8; i++) prog_tick_probe();  // the last hash and done are counted
  snapshot_until(g_plog.starts.size());  // the last call is over
  for (size_t k = 0; k < g_prog.regions.size(); k++) {
    const Region& r = g_prog.regions[k];
    write_file(r.final_path, read_region(r));
    // a region of a call that never started (a halt before it) holds the end's bytes
    write_file(r.path, k < g_at_call.size() ? g_at_call[k] : read_region(r));
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto list = [](const std::vector<uint64_t>& v) {
    std::ostringstream o;
    for (size_t i = 0; i < v.size(); i++) o << (i ? ", " : "") << v[i];
    return o.str();
  };
  res << "{\"mode\": \"" << (g_prog.seq ? "seq" : "host") << "\", \"edges\": " << (g_cycle - edge0)
      << ", \"wall_s\": " << wall << ", \"polls\": " << polls << ", \"starts\": [" << list(g_plog.starts)
      << "], \"dones\": [" << list(g_plog.dones) << "], \"hashes\": [";
  for (size_t i = 0; i < g_plog.hashes.size(); i++)
    res << (i ? ", " : "") << "[" << g_plog.hashes[i].first << ", " << g_plog.hashes[i].second << "]";
  res << "], \"trace_first\": " << trace_first << ", \"trace\": [";
  for (size_t i = 0; i < trace.size(); i++) res << (i ? ", " : "") << trace[i];
  res << "], \"reads\": {";
  for (size_t i = 0; i < got.size(); i++)
    res << (i ? ", " : "") << "\"" << got[i].first << "\": " << got[i].second;
  res << "}, \"calls\": [";
  for (size_t i = 0; i < calls_json.size(); i++) res << (i ? ", " : "") << calls_json[i];
  res << "]}";
  g_result_rows.push_back(res.str());
}
