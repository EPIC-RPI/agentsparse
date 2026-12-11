// Host of the kernel's TAPA graph in TAPA's software simulation (sim/tapa/): the same inputs,
// outputs and comparison as the threaded software kernel (the study's kernel_sim.cpp and sim/run.sh, not in this snapshot).
// Two builds: with DK_KERNEL_TU the host of the kernel program (dk_kernel.cpp: every task
// real, the real attention path, the packed K/V ports; checked against DkEmulatorUnit);
// without, the stand-in graphs gen/dk_top_toyB.h and dk_top_toyD.h (P5 attention stand-in).
//
//   tapa_sim DATA_DIR OUT_DIR
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <iterator>

#include "tasks.h"
#ifdef DK_KERNEL_TU
// The kernel program (dk_kernel.cpp, a unit of its own: every task real) is linked in; this
// unit is only its host. Its top, as gen/dk_kernel_<config>.h defines it:
// (DK_SB, the 32-master map of toy-Dm and l1b: the small tables are regions of two buffers,
// sba and sbb, kernel contract 3.10; the region bases are the merged params.h's.)
void dk_top(uint32_t n_steps, uint32_t pos0, uint32_t tok0, uint32_t mode, uint32_t probe,
            uint32_t eos, uint32_t attn_frames, uint32_t attn_dense,
#ifdef DK_SB
            tapa::mmaps<m256, SQ_P> w, tapa::mmaps<m256, SQ_N_KV> kv, tapa::mmap<m256> sba,
            tapa::mmap<m256> sbb,
#else
            tapa::mmap<m256> emb,
            tapa::mmap<ap_uint<32>> tokin, tapa::mmap<m256> gains, tapa::mmap<m256> rope,
            tapa::mmaps<m256, SQ_P> w, tapa::mmap<m256> dump, tapa::mmap<m256> kvtab,
            tapa::mmaps<m256, SQ_N_KV> kv, tapa::mmap<ap_uint<64>> stat,
#endif
            uint32_t attn_frames_u,
            uint32_t attn_dense_u, uint32_t probe_w, uint32_t kv_bytes_rmux,
            uint64_t kv_bytes_mem, uint64_t kv_bytes_app, uint32_t rmux_eng0,
#if SQ_E == 2
            uint32_t rmux_eng1,
#endif
            uint32_t kv_cap, uint32_t hq_f0, uint32_t hq_f1, uint32_t hq_f2, uint32_t hq_f3,
            uint64_t opnd_base_0, uint64_t opnd_base_1, uint64_t opnd_base_2,
            uint64_t opnd_base_3, uint32_t opnd_bytes_0, uint32_t opnd_bytes_1,
            uint32_t opnd_bytes_2, uint32_t opnd_bytes_3);
void dk_done_trace(const ap_uint<136> &t) { done_trace.push_back(t); }
void dk_watch_reg(const std::string &name, std::function<bool()> empty,
                  std::function<bool()> full) {
  dk_watch.push_back({name, empty, full});
}
#else
#include DK_TOP_GEN
#endif

using mvec = std::vector<m256, tapa::aligned_allocator<m256>>;

// REC_BYTES(probe) (contract 3.8) and one layer's level-2 bytes
static size_t layer_bytes() {
  return (size_t)(32 + D) + KV * GQ * HD + (32 + NH * HD) + (32 + D) + (32 + FF);
}
static size_t rec_bytes(int probe) {
  return 32 + (probe >= 1 ? (size_t)4 * D * (L + 1) : 0) +
         (probe == 2 ? L * layer_bytes() + 32 + D : 0);
}

// The dump p_wr wrote for one call (n steps from run step s0), as the probe lines the
// system-check writer reads (sim/write_rundir.py); the last step's token for a next call.
static void parse_dump(const mvec &dump, int n, int s0, int probe, FILE *f) {
  auto byte = [&](size_t a) { return (uint8_t)dump[a / 32](8 * (a % 32) + 7, 8 * (a % 32)); };
  auto u32 = [&](size_t a) {
    return (uint32_t)byte(a) | (uint32_t)byte(a + 1) << 8 | (uint32_t)byte(a + 2) << 16 |
           (uint32_t)byte(a + 3) << 24;
  };
  const size_t rb = rec_bytes(probe), b2 = 32 + (size_t)4 * D * (L + 1);
  auto tap = [&](unsigned s, int l, int site, size_t a, int codes) {
    fprintf(f, "tap %u %d %d %u", s, l, site, (unsigned)byte(a + 4));  // header [39:32]: z
    for (int i = 0; i < codes; i++) fprintf(f, " %u", (unsigned)byte(a + 32 + i));
    fprintf(f, "\n");
  };
  for (int k = 0; k < n; k++) {
    const size_t r = (size_t)k * rb;
    const unsigned s = s0 + k;
    if (u32(r + 28) != 0x544B5244u) fprintf(f, "bad_record %u\n", s);
    fprintf(f, "tokin %u %u\n", s, u32(r + 4));
    for (int l = 0; probe >= 1 && l <= L; l++) {
      fprintf(f, "block_in %u %d", s, l);
      for (int c = 0; c < D; c++) fprintf(f, " %08x", u32(r + 32 + (size_t)4 * (D * l + c)));
      fprintf(f, "\n");
    }
    for (int l = 0; probe == 2 && l < L; l++) {
      size_t a = r + b2 + l * layer_bytes();
      tap(s, l, 0, a, D);
      a += 32 + D;
      fprintf(f, "qcodes %u %d", s, l);
      for (int i = 0; i < KV * GQ * HD; i++) fprintf(f, " %d", (int)(int8_t)byte(a + i));
      fprintf(f, "\n");
      a += KV * GQ * HD;
      tap(s, l, 1, a, NH * HD);
      a += 32 + NH * HD;
      tap(s, l, 2, a, D);
      a += 32 + D;
      tap(s, l, 3, a, FF);
    }
    if (probe == 2) tap(s, L, 4, r + b2 + L * layer_bytes(), D);
    fprintf(f, "token %u %u %08x %u %08x %u\n", s, u32(r), u32(r + 8), u32(r + 12), u32(r + 16),
            u32(r + 20));
    last_token = (int)u32(r);
  }
}

// A call that does not end in DK_WATCHDOG seconds (default 300) is a hang: the channels
// still holding words are printed, the summary says so, and the run fails.
static std::atomic<bool> call_done{false};
static void watchdog(const std::string out) {
  const char *e = getenv("DK_WATCHDOG");
  const int lim = e ? atoi(e) : 300;
  for (int t = 0; t < 10 * lim; t++) {
    if (call_done) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  fprintf(stderr, "SIM DEADLOCK: the call did not end in %d s; channels holding words:\n", lim);
  for (auto &w : dk_watch)
    if (!w.empty()) fprintf(stderr, "  %-16s%s\n", w.name.c_str(), w.full() ? " (full)" : "");
  FILE *f = fopen((out + "/summary.txt").c_str(), "w");
  fprintf(f, "deadlock 1\n");
  fclose(f);
  std::_Exit(3);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: tapa_sim DATA_DIR OUT_DIR\n");
    return 2;
  }
  load_all(argv[1]);
  const std::string out = argv[2];
  probe_path = out + "/probes.txt";
  if (P != SQ_P || KV != SQ_N_KV || E != SQ_E || L != SQ_L) {
    fprintf(stderr, "dims.txt is not the configuration this binary was built for\n");
    return 2;
  }
  // the packed buffers (the kernel's DDR[0] and HBM images, sim/make_inputs.py)
  auto beats = [&](const std::string &name) {
    std::ifstream f(D_.dir + "/" + name, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    b.resize((b.size() + 31) / 32 * 32, 0);
    std::vector<m256, tapa::aligned_allocator<m256>> v(b.size() / 32);
    for (size_t i = 0; i < v.size(); i++)
      for (int k = 0; k < 32; k++) v[i](8 * k + 7, 8 * k) = (uint8_t)b[32 * i + k];
    return v;
  };
  auto emb = beats("img_emb.bin"), gains = beats("img_gains.bin"), rope = beats("img_rope.bin");
  std::array<std::vector<m256, tapa::aligned_allocator<m256>>, SQ_P> w;
  for (int k = 0; k < SQ_P; k++) w[k] = beats("img_w_port" + std::to_string(k) + ".bin");
#ifdef DK_KERNEL_TU
  // the real attention path: the K/V ports (layer l's tail at l KV_IMG_STRIDE) and kvtab,
  // as the host packs them; the appends land in these buffers and are read back from them
  auto kvtab = beats("img_kvtab.bin");
  std::array<std::vector<m256, tapa::aligned_allocator<m256>>, SQ_N_KV> kv;
  for (int j = 0; j < SQ_N_KV; j++) kv[j] = beats("img_kv_port" + std::to_string(j) + ".bin");
  const uint32_t stride = (uint32_t)D_["KVSTRIDE"];
  // where a layer's raw tail is: at the image's base from position 0 (the tail-only image),
  // or at TAILBASE from position BOUNDARY (a sparse call's paged image: the prompt before
  // the boundary is in pages, which this host does not read back)
  const size_t tail_base = D_.dim.count("TAILBASE") ? (size_t)D_["TAILBASE"] : 0;
  const int boundary = D_.dim.count("BOUNDARY") ? (int)D_["BOUNDARY"] : 0;
  // the packer's kv_bytes; injected errors: KVB cuts the scalar (attn_rmux and kv_mem see
  // it), KVB_RMUX only attn_rmux's copy (a read refusal alone: not a card's case, where the
  // two are one scalar)
  const uint32_t kvb = D_.dim.count("KVB") ? (uint32_t)D_["KVB"] : (uint32_t)D_["KVBYTES"];
  const uint32_t kvb_rmux = D_.dim.count("KVB_RMUX") ? (uint32_t)D_["KVB_RMUX"] : kvb;
  static_assert(SQ_E == 1 || SQ_E == 2, "the rmux_eng scalars below: one or two engines");
#endif
  // one call, or (DK_SPLIT=N1) two calls back to back with every task's state kept
  // between them: the second continues at pos0 + N1 from the first's last token, its
  // rotary rows and forced tokens the run's from step N1 on
  const int n_all = NSTEPS, split = getenv("DK_SPLIT") ? atoi(getenv("DK_SPLIT")) : 0;
  std::vector<int> calls = split > 0 && split < n_all ? std::vector<int>{split, n_all - split}
                                                      : std::vector<int>{n_all};
  int pos = D_["POS0"], tok = D_["TOK0"], total_done = 0;
  uint64_t status_or = 0;
  FILE *pf = fopen(probe_path.c_str(), "w");
  FILE *df = fopen((out + "/done.txt").c_str(), "w");
  std::thread wd(watchdog, out);
  for (int n : calls) {
    mvec dump((n * rec_bytes(D_["PROBE"]) + 31) / 32);
    std::vector<ap_uint<32>, tapa::aligned_allocator<ap_uint<32>>> tokin(n + 1);
    for (int s = 0; s < n; s++) tokin[s] = (uint32_t)D_.forced[step_off + s];
    std::vector<m256, tapa::aligned_allocator<m256>> rope_c(
        rope.begin() + (size_t)step_off * HD * 4 / 32, rope.end());
    AFRAMES = n * L * KV / E;
    if (D_.dim.count("AF_DELTA")) AFRAMES += (int)D_["AF_DELTA"];  // an injected error
    dk_watch.clear();
    // kv_cap: the positions the K/V images hold (the packer's capacity; an injected error
    // makes it one short of the call)
    const uint32_t kv_cap = (uint32_t)(D_["KVCAP"] + (D_.dim.count("KVCAP_DELTA") ? D_["KVCAP_DELTA"] : 0));
    // HADQ: the per-layer shifts F as the scalars hq_f0..3 (kernel contract 2.1)
    uint32_t hq[4];
    for (int i = 0; i < 4; i++) {
      const std::string k = "HQF" + std::to_string(i);
      hq[i] = D_.dim.count(k) ? (uint32_t)D_[k.c_str()] : 0u;
    }
#ifdef DK_KERNEL_TU
    std::vector<ap_uint<64>, tapa::aligned_allocator<ap_uint<64>>> stat_v(SQ_N_WORDS);
    // DK_BITSTREAM: empty, the software simulation; a .xo, TAPA's RTL co-simulation of the
    // packed kernel; a .xclbin, the card (TAPA's runtime on XRT)
    const std::string bitstream = getenv("DK_BITSTREAM") ? getenv("DK_BITSTREAM") : "";
#ifdef DK_SB
    // sba: the embedding rows, the call's forced tokens (u32 a step, from the region's
    // base), the gain rows and kvtab at their region bases; sbb: the rotary rows of the
    // call's positions (the row index is the call's step), then room for the status block
    // and the dump's records. One buffer a master, as the card's host packs them.
    mvec sba((SBA_TAB_BASE + SBA_TAB_BYTES + 31) / 32);
    mvec sbb((SBB_DUMP_BASE + n * rec_bytes(D_["PROBE"]) + 31) / 32 + 1);
    {
      auto put = [](mvec &dst, size_t base, const mvec &src, size_t room, const char *what) {
        if (src.size() * 32 > (room + 31) / 32 * 32) {
          fprintf(stderr, "%s: %zu bytes do not fit its region of %zu\n", what, src.size() * 32, room);
          std::_Exit(2);
        }
        std::copy(src.begin(), src.end(), dst.begin() + base / 32);
      };
      put(sba, SBA_EMB_BASE, emb, SBA_EMB_BYTES, "emb");
      put(sba, SBA_GAIN_BASE, gains, SBA_GAIN_BYTES, "gains");
      put(sba, SBA_TAB_BASE, kvtab, SBA_TAB_BYTES, "kvtab");
      for (int s = 0; s < n; s++)
        sba[SBA_TOK_BASE / 32 + s / 8](32 * (s % 8) + 31, 32 * (s % 8)) = tokin[s];
      put(sbb, SBB_ROPE_BASE, rope_c, SBB_ROPE_BYTES, "rope");
    }
    tapa::invoke(dk_top, bitstream, (uint32_t)n, (uint32_t)pos, (uint32_t)tok, (uint32_t)D_["MODE"],
                 (uint32_t)D_["PROBE"], (uint32_t)D_["EOS"], (uint32_t)AFRAMES,
                 (uint32_t)D_["ADENSE"], tapa::read_only_mmaps<m256, SQ_P>(w),
                 tapa::read_write_mmaps<m256, SQ_N_KV>(kv), tapa::read_only_mmap<m256>(sba),
                 tapa::read_write_mmap<m256>(sbb), (uint32_t)AFRAMES,
#else
    tapa::invoke(dk_top, bitstream, (uint32_t)n, (uint32_t)pos, (uint32_t)tok, (uint32_t)D_["MODE"],
                 (uint32_t)D_["PROBE"], (uint32_t)D_["EOS"], (uint32_t)AFRAMES,
                 (uint32_t)D_["ADENSE"], tapa::read_only_mmap<m256>(emb),
                 tapa::read_only_mmap<ap_uint<32>>(tokin), tapa::read_only_mmap<m256>(gains),
                 tapa::read_only_mmap<m256>(rope_c), tapa::read_only_mmaps<m256, SQ_P>(w),
                 tapa::write_only_mmap<m256>(dump), tapa::read_only_mmap<m256>(kvtab),
                 tapa::read_write_mmaps<m256, SQ_N_KV>(kv),
                 tapa::write_only_mmap<ap_uint<64>>(stat_v), (uint32_t)AFRAMES,
#endif
                 (uint32_t)D_["ADENSE"], (uint32_t)D_["PROBE"], kvb_rmux, (uint64_t)kvb,
                 (uint64_t)kvb, 0u,
#if SQ_E == 2
                 1u,
#endif
                 kv_cap, hq[0], hq[1], hq[2], hq[3],
                 (uint64_t)0, (uint64_t)0, (uint64_t)0, (uint64_t)0, 0u, 1u << 31, 0u, 0u);
#ifdef DK_SB  // the status block and the dump, read back from their regions of sbb
    for (int i = 0; i < SQ_N_WORDS; i++)
      stat_v[i] = sbb[SBB_STAT_BASE / 32 + i / 4](64 * (i % 4) + 63, 64 * (i % 4));
    std::copy(sbb.begin() + SBB_DUMP_BASE / 32,
              sbb.begin() + SBB_DUMP_BASE / 32 + dump.size(), dump.begin());
#endif
    for (int i = 0; i < SQ_N_WORDS; i++) stat_mem[i] = (uint64_t)stat_v[i];
    if (calls.size() == 1) {  // the buffers as a card run reads them back (card/read_run.py)
      FILE *b = fopen((out + "/dump.bin").c_str(), "wb");
      for (auto &w : dump)
        for (int k = 0; k < 32; k++) fputc((int)(uint8_t)w(8 * k + 7, 8 * k), b);
      fclose(b);
      b = fopen((out + "/stat.bin").c_str(), "wb");
      for (auto &w : stat_v)
        for (int k = 0; k < 8; k++) fputc((int)(uint8_t)w(8 * k + 7, 8 * k), b);
      fclose(b);
    }
#else
    tapa::invoke(dk_top, "", (uint32_t)n, (uint32_t)pos, (uint32_t)tok, (uint32_t)D_["MODE"],
                 (uint32_t)D_["PROBE"], (uint32_t)D_["EOS"], (uint32_t)AFRAMES,
                 (uint32_t)D_["ADENSE"], kv_cap, hq[0], hq[1], hq[2], hq[3],
                 tapa::read_only_mmap<m256>(emb),
                 tapa::read_only_mmap<ap_uint<32>>(tokin), tapa::read_only_mmap<m256>(gains),
                 tapa::read_only_mmap<m256>(rope_c), tapa::read_only_mmaps<m256, SQ_P>(w),
                 tapa::write_only_mmap<m256>(dump));
#endif
#ifdef DK_KERNEL_TU
    // a call that continues this one: the host re-derives kvtab (contract 3.5, 3.7) from the
    // image as this call left it: each template's n_tail for the next call's first row, and
    // the held-beat seed, the sv beat of the page holding the next pos0
    {
      const int T = 16, raw = 2 * T + 2 * T * HD, ks = 128 + 8 * HD, np = pos + n;
      auto set = [&](std::vector<m256, tapa::aligned_allocator<m256>> &v, size_t a, uint8_t b) {
        v[a / 32](8 * (a % 32) + 7, 8 * (a % 32)) = b;
      };
      for (int l = 0; l < L; l++)
        for (int j = 0; j < KV; j++) {
          const size_t o = (size_t)(l * KV + j) * ks;
          set(kvtab, o + 28, (uint8_t)((np + 1 - boundary) & 0xFF));
          set(kvtab, o + 29, (uint8_t)((np + 1 - boundary) >> 8));
          kvtab[(o + 96 + 8 * HD) / 32] =
              kv[j][((size_t)l * stride + tail_base + (size_t)((np - boundary) / T) * raw) / 32];
        }
    }
#endif
    parse_dump(dump, n, pos - (int)D_["POS0"], (int)D_["PROBE"], pf);
    fprintf(df, "call %d\n", n);  // then: port unit status phase layer inst value
    for (const auto &t : done_trace)
      fprintf(df, "%u %u %u %u %u %u %llu\n", (unsigned)t(135, 128), (unsigned)t(71, 64),
              (unsigned)t(79, 72), (unsigned)t(87, 80), (unsigned)t(95, 88),
              (unsigned)t(103, 96), (unsigned long long)t(63, 0));
    done_trace.clear();
    status_or |= stat_mem[1];
    total_done += (int)stat_mem[2];
    pos += n;
    tok = last_token;
    step_off += n;
  }
  fclose(pf);
  fclose(df);
  call_done = true;
  wd.join();
  stat_mem[2] = total_done;  // the run's steps (one call: the call's)
  stat_mem[1] = status_or;
  FILE *f = fopen((out + "/stat.txt").c_str(), "w");
  for (int i = 0; i < SQ_N_WORDS; i++) fprintf(f, "%d %llu\n", i, (unsigned long long)stat_mem[i]);
  fclose(f);
#ifdef DK_KERNEL_TU
  for (int j = 0; j < KV; j++) {  // the K/V ports after the call (sim/check_fault.py)
    FILE *b = fopen((out + "/kv_after" + std::to_string(j) + ".bin").c_str(), "wb");
    for (auto &w : kv[j])
      for (int k = 0; k < 32; k++) fputc((int)(uint8_t)w(8 * k + 7, 8 * k), b);
    fclose(b);
  }
#endif
  f = fopen((out + "/kv.txt").c_str(), "w");
#ifdef DK_KERNEL_TU
  // the tails as the image holds them after the call (contract 3.5: raw page [sv][keys]
  // [values]): the prompt's tokens, which the system check guards, and the appends
  {
    const int T = 16, raw = 2 * T + 2 * T * HD;
    auto byte = [&](int j, size_t a) { return (uint8_t)kv[j][a / 32](8 * (a % 32) + 7, 8 * (a % 32)); };
    for (int l = 0; l < L; l++)
      for (int j = 0; j < KV; j++)
        for (int t = boundary; t < D_["N0"] + total_done; t++) {  // the prompt's tail (guarded) and the appends
          const size_t pa = (size_t)l * stride + tail_base + (size_t)((t - boundary) / T) * raw;
          const int slot = t % T;
          fprintf(f, "kv %d %d %d %u", l, j, t,
                  (unsigned)(byte(j, pa + 2 * slot) | byte(j, pa + 2 * slot + 1) << 8));
          for (int c = 0; c < HD; c++) fprintf(f, " %d", (int8_t)byte(j, pa + 2 * T + HD * slot + c));
          for (int c = 0; c < HD; c++)
            fprintf(f, " %d", (int8_t)byte(j, pa + 2 * T + T * HD + HD * slot + c));
          fprintf(f, "\n");
        }
  }
  if (false)
#endif
  for (int l = 0; l < L; l++)
    for (int j = 0; j < KV; j++) {
      const auto &hk = D_.hk[l * KV + j], &hv = D_.hv[l * KV + j];
      const auto &hsv = D_.hsv[l * KV + j];
      for (size_t t = 0; t < hsv.size(); t++) {
        fprintf(f, "kv %d %d %zu %u", l, j, t, hsv[t]);
        for (int c = 0; c < HD; c++) fprintf(f, " %d", hk[t * HD + c]);
        for (int c = 0; c < HD; c++) fprintf(f, " %d", hv[t * HD + c]);
        fprintf(f, "\n");
      }
    }
  fclose(f);
  f = fopen((out + "/summary.txt").c_str(), "w");
  fprintf(f, "deadlock 0\nqkv_mismatch %d\nstatus %llu\nsteps_done %llu\ncalls %zu\n",
          (int)qkv_mismatch, (unsigned long long)stat_mem[1], (unsigned long long)stat_mem[2],
          calls.size());
  fclose(f);
  printf("qkv_mismatch %d status 0x%llx steps_done %llu\n", (int)qkv_mismatch,
         (unsigned long long)stat_mem[1], (unsigned long long)stat_mem[2]);
  return 0;
}
