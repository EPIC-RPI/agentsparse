// C testbench for dk_seq: every case under VEC_DIR (written by model/gen_vectors.py from the
// reference sequencer) is one kernel call. The units' done tokens of the whole call are
// put on the done bus first, in the order the units answer (dk_seq holds a token whose
// port has no command outstanding until it has written one); one call runs; every word on
// the command bus (with its port) and every stat write must equal the golden, in order,
// with nothing left on any stream, but the one stop word to the clock. The clock's FIFO is
// left empty (the sequencer reads it non-blocking: its clock words are then 0); the stat
// words that measure time (SQ_TIMING_WORD, from seq_table.TIMING_WORDS) have no golden value
// and are compared for presence only. Expected values are only read, never re-derived (rule G5). The cases run in
// one process, one call after another, no reset between them.
#include <cstdio>
#include <string>
#include <vector>

#include "dk_seq.h"
#include "hls_tb.h"

void dk_seq(u32 n_steps, u32 pos0, u32 tok0, u32 mode, u32 probe, u32 eos, u32 attn_frames,
            u32 attn_dense, u32 kv_cap, u32 hq_f0, u32 hq_f1, u32 hq_f2, u32 hq_f3,
            hls::stream<bus_t> &cmd, hls::stream<bus_t> &done,
            hls::stream<stat_t> &stat, hls::stream<u64> &clk_now,
            hls::stream<clk_stop_t> &clk_stop);

static bus_t w136(const std::vector<uint32_t> &a, size_t i) {
  bus_t w = 0;
  for (int k = 0; k < 4; k++) w((32 * k) + 31, 32 * k) = a[5 * i + k];
  w(135, 128) = a[5 * i + 4];
  return w;
}

static int run_case(const std::string &dir) {
  static hls::stream<bus_t> cmd, done;
  static hls::stream<stat_t> stat;
  static hls::stream<u64> clk_now;
  static hls::stream<clk_stop_t> clk_stop;
  int bad = 0;
  const size_t nd = (size_t)hls_tb::meta(dir, "n_done_bus");
  const auto d = hls_tb::load<uint32_t>(dir, "done_bus", 5 * nd, 5 * nd);
  for (size_t i = 0; i < nd; i++) done.write(w136(d, i));
  dk_seq((u32)hls_tb::meta(dir, "n_steps"), (u32)hls_tb::meta(dir, "pos0"),
         (u32)hls_tb::meta(dir, "tok0"), (u32)hls_tb::meta(dir, "mode"),
         (u32)hls_tb::meta(dir, "probe"), (u32)hls_tb::meta(dir, "eos"),
         (u32)hls_tb::meta(dir, "attn_frames"), (u32)hls_tb::meta(dir, "attn_dense"),
         (u32)hls_tb::meta(dir, "kv_cap"), (u32)hls_tb::meta(dir, "hq_f0"),
         (u32)hls_tb::meta(dir, "hq_f1"), (u32)hls_tb::meta(dir, "hq_f2"),
         (u32)hls_tb::meta(dir, "hq_f3"), cmd, done, stat, clk_now, clk_stop);
  const size_t nc = (size_t)hls_tb::meta(dir, "n_cmd_bus");
  const auto a = hls_tb::load<uint32_t>(dir, "cmd_bus", 5 * nc, 5 * nc);
  for (size_t i = 0; i < nc; i++) {
    if (cmd.empty()) {
      if (bad++ < 8) fprintf(stderr, "  cmd bus: %zu of %zu words\n", i, nc);
      break;
    }
    const bus_t got = cmd.read();
    if (got != w136(a, i) && bad++ < 8)
      fprintf(stderr, "  cmd bus [%zu]: got %s want %s\n", i, got.to_string(16).c_str(),
              w136(a, i).to_string(16).c_str());
  }
  while (!cmd.empty()) {
    cmd.read();
    if (bad++ < 8) fprintf(stderr, "  cmd bus: extra word\n");
  }
  const size_t ns = (size_t)hls_tb::meta(dir, "n_stat");
  const auto st = hls_tb::load<uint32_t>(dir, "stat", 4 * ns, 4 * ns);
  for (size_t i = 0; i < ns; i++) {
    if (stat.empty()) {
      if (bad++ < 8) fprintf(stderr, "  stat: %zu of %zu writes\n", i, ns);
      break;
    }
    const stat_t got = stat.read();
    const uint32_t idx = st[4 * i + 2];
    const uint64_t want = (uint64_t)st[4 * i] | ((uint64_t)st[4 * i + 1] << 32);
    const bool timing = SQ_TIMING_WORD(idx);  // trips and clock words: presence only
    const bool same = (uint32_t)got(79, 64) == idx && (uint32_t)got[80] == st[4 * i + 3] &&
                      (timing || (uint64_t)got(63, 0) == want);
    if (!same && bad++ < 8)
      fprintf(stderr, "  stat[%zu]: got word %u = %llx last %u, want word %u = %llx\n", i,
              (unsigned)got(79, 64), (unsigned long long)(uint64_t)got(63, 0),
              (unsigned)got[80], idx, (unsigned long long)want);
  }
  while (!stat.empty()) {
    stat.read();
    if (bad++ < 8) fprintf(stderr, "  stat: extra write\n");
  }
  if (clk_stop.empty()) {
    if (bad++ < 8) fprintf(stderr, "  clock: no stop word\n");
  } else {
    clk_stop.read();
  }
  while (!clk_stop.empty()) {
    clk_stop.read();
    if (bad++ < 8) fprintf(stderr, "  clock: extra stop word\n");
  }
  while (!done.empty()) {
    done.read();
    if (bad++ < 8) fprintf(stderr, "  done bus: token not taken\n");
  }
  return bad;
}

int main() { return hls_tb::run_all(run_case); }
