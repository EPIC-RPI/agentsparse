// Host of the kernel program in the 32-master form (the l1b kernel; toy-Dm too) for one call
// prepared by card/l1b_call.py: every buffer and scalar from the call's call.txt, in the
// order of dk_top's arguments. TAPA's software simulation, its RTL co-simulation
// (DK_BITSTREAM=<.xo>) or the card (<.xclbin>) alike; the buffers the kernel writes (the
// K/V ports, sbb with the status block and the dump) are written back to the files call.txt
// names, for card/l1b_read.py.
//
//   tapa_sim_l1b CALL_DIR/call.txt
//
// It checks nothing itself: a call that does not end in DK_WATCHDOG seconds (default
// 86,400) is reported and the process exits 3.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <ap_int.h>
#include <tapa.h>

#include "params.h"
#include "seq_table.h"

typedef ap_uint<256> m256;
using mvec = std::vector<m256, tapa::aligned_allocator<m256>>;

void dk_top(uint32_t n_steps, uint32_t pos0, uint32_t tok0, uint32_t mode, uint32_t probe,
            uint32_t eos, uint32_t attn_frames, uint32_t attn_dense, tapa::mmaps<m256, SQ_P> w,
            tapa::mmaps<m256, SQ_N_KV> kv, tapa::mmap<m256> sba, tapa::mmap<m256> sbb,
            uint32_t attn_frames_u, uint32_t attn_dense_u, uint32_t probe_w,
            uint32_t kv_bytes_rmux, uint64_t kv_bytes_mem, uint64_t kv_bytes_app,
            uint32_t rmux_eng0,
#if SQ_E == 2
            uint32_t rmux_eng1,
#endif
            uint32_t kv_cap, uint32_t hq_f0, uint32_t hq_f1, uint32_t hq_f2, uint32_t hq_f3,
            uint64_t opnd_base_0, uint64_t opnd_base_1, uint64_t opnd_base_2,
            uint64_t opnd_base_3, uint32_t opnd_bytes_0, uint32_t opnd_bytes_1,
            uint32_t opnd_bytes_2, uint32_t opnd_bytes_3);
static_assert(SQ_E == 1 || SQ_E == 2, "one or two engines");

static mvec load(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(2);
  }
  const size_t n = (size_t)f.tellg();
  std::vector<char> b((n + 31) / 32 * 32, 0);
  f.seekg(0);
  f.read(b.data(), (std::streamsize)n);
  mvec v(b.size() / 32);
  for (size_t i = 0; i < v.size(); i++)
    for (int k = 0; k < 4; k++) {
      uint64_t x = 0;
      for (int q = 0; q < 8; q++) x |= (uint64_t)(uint8_t)b[32 * i + 8 * k + q] << (8 * q);
      v[i](64 * k + 63, 64 * k) = x;
    }
  return v;
}
static void store(const std::string &path, const mvec &v) {
  FILE *f = fopen(path.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
  for (const auto &w : v)
    for (int k = 0; k < 4; k++) {
      const uint64_t x = (uint64_t)w(64 * k + 63, 64 * k);
      fwrite(&x, 8, 1, f);
    }
  fclose(f);
}

static std::atomic<bool> call_done{false};
static void watchdog() {
  const char *e = getenv("DK_WATCHDOG");
  const long lim = e ? atol(e) : 86400;
  for (long t = 0; t < 10 * lim; t++) {
    if (call_done) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  fprintf(stderr, "SIM DEADLOCK: the call did not end in %ld s\n", lim);
  std::_Exit(3);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: tapa_sim_l1b CALL_DIR/call.txt\n");
    return 2;
  }
  std::map<std::string, uint64_t> sc;
  std::map<std::string, mvec> buf;
  std::map<std::string, std::string> back;
  std::ifstream cf(argv[1]);
  for (std::string line; std::getline(cf, line);) {
    std::istringstream ls(line);
    std::string kind, name, a, b;
    ls >> kind >> name >> a >> b;
    if (kind == "scalar") sc[name] = std::stoull(a);
    if (kind == "in" || kind == "inout") buf[name] = load(a);
    if (kind == "inout") back[name] = b;
  }
  auto S = [&](const char *n) {
    if (!sc.count(n)) {
      fprintf(stderr, "call.txt has no scalar %s\n", n);
      std::exit(2);
    }
    return sc[n];
  };
  std::array<mvec, SQ_P> w;
  std::array<mvec, SQ_N_KV> kv;
  for (int k = 0; k < SQ_P; k++) {
    const std::string n = "w_" + std::to_string(k);
    if (!buf.count(n)) {
      fprintf(stderr, "call.txt has no buffer %s (this binary: P = %d)\n", n.c_str(), SQ_P);
      return 2;
    }
    w[k] = std::move(buf[n]);
  }
  for (int j = 0; j < SQ_N_KV; j++) {
    const std::string n = "kv_" + std::to_string(j);
    if (!buf.count(n)) {
      fprintf(stderr, "call.txt has no buffer %s\n", n.c_str());
      return 2;
    }
    kv[j] = std::move(buf[n]);
  }
  if (!buf.count("sba") || !buf.count("sbb") || buf.count("w_" + std::to_string(SQ_P))) {
    fprintf(stderr, "call.txt is not this binary's map (sba, sbb, P = %d)\n", SQ_P);
    return 2;
  }
  mvec &sba = buf["sba"], &sbb = buf["sbb"];
  const std::string bitstream = getenv("DK_BITSTREAM") ? getenv("DK_BITSTREAM") : "";
  std::thread wd(watchdog);
  const auto t0 = std::chrono::steady_clock::now();
  tapa::invoke(dk_top, bitstream, (uint32_t)S("n_steps"), (uint32_t)S("pos0"),
               (uint32_t)S("tok0"), (uint32_t)S("mode"), (uint32_t)S("probe"),
               (uint32_t)S("eos"), (uint32_t)S("attn_frames"), (uint32_t)S("attn_dense"),
               tapa::read_only_mmaps<m256, SQ_P>(w), tapa::read_write_mmaps<m256, SQ_N_KV>(kv),
               tapa::read_only_mmap<m256>(sba), tapa::read_write_mmap<m256>(sbb),
               (uint32_t)S("attn_frames_u"), (uint32_t)S("attn_dense_u"), (uint32_t)S("probe_w"),
               (uint32_t)S("kv_bytes_rmux"), (uint64_t)S("kv_bytes_mem"),
               (uint64_t)S("kv_bytes_app"), (uint32_t)S("rmux_eng0"),
#if SQ_E == 2
               (uint32_t)S("rmux_eng1"),
#endif
               (uint32_t)S("kv_cap"), (uint32_t)S("hq_f0"), (uint32_t)S("hq_f1"),
               (uint32_t)S("hq_f2"), (uint32_t)S("hq_f3"), (uint64_t)S("opnd_base_0"), (uint64_t)S("opnd_base_1"),
               (uint64_t)S("opnd_base_2"), (uint64_t)S("opnd_base_3"),
               (uint32_t)S("opnd_bytes_0"), (uint32_t)S("opnd_bytes_1"),
               (uint32_t)S("opnd_bytes_2"), (uint32_t)S("opnd_bytes_3"));
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  call_done = true;
  wd.join();
  for (int j = 0; j < SQ_N_KV; j++) store(back["kv_" + std::to_string(j)], kv[j]);
  store(back["sbb"], sbb);
  const uint64_t st = (uint64_t)sbb[SBB_STAT_BASE / 32](127, 64);
  printf("call ended in %.1f s; stat word 1 = 0x%llx, steps_done %llu\n", secs,
         (unsigned long long)st, (unsigned long long)(uint64_t)sbb[SBB_STAT_BASE / 32](191, 128));
  return 0;
}
