// The parts of the software-simulated kernel shared by the threaded build (kernel_sim.cpp: the study's, not in this snapshot, as it no longer compiles)
// and the TAPA graph (tapa/dk_top.cpp): the host's data and the stand-in tasks (see
// standins.h). Included after hls_compat.h, the element tasks and dk_seq.
#ifndef KERNEL_PARTS_H
#define KERNEL_PARTS_H
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <iterator>
#include <vector>

#include "standins.h"


// .. the host's data .......................................................................
struct Data {
  std::map<std::string, long long> dim;
  std::string dir;
  long long operator[](const char *k) const {
    auto it = dim.find(k);
    if (it == dim.end()) {
      fprintf(stderr, "dims.txt lacks %s\n", k);
      exit(2);
    }
    return it->second;
  }
  template <class T>
  std::vector<T> load(const std::string &name, size_t n) const {
    std::vector<T> v(n);
    FILE *f = fopen((dir + "/" + name).c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) {
      fprintf(stderr, "cannot read %s (%zu)\n", name.c_str(), n);
      exit(2);
    }
    fclose(f);
    return v;
  }
  std::vector<int8_t> emb, kc, vc;
  std::vector<uint16_t> emb_m;
  std::vector<int8_t> emb_e;
  std::vector<float> gain, rope, sigma;
  std::vector<int32_t> forced;
  std::vector<int64_t> exp2;
  std::map<std::string, std::vector<int8_t>> w, e;
  std::map<std::string, std::vector<uint16_t>> m;
  std::vector<uint8_t> head_lo;
  std::vector<std::vector<uint8_t>> wport;  // the packed weight ports (img_w_port<k>.bin)
  // history per (layer, KV head): k, v codes and sv, prompt then appended
  std::vector<std::vector<int8_t>> hk, hv;
  std::vector<std::vector<uint16_t>> hsv;
};
Data D_;
static int L, D, FF, NH, KV, HD, GQ, V, P, E, QKV, NSTEPS, AFRAMES;
// the call's first step within the run (a back-to-back second call: the steps before it);
// the stand-ins that read per-step host data (the d_qkv trace, forced tokens, the probe
// records) index it by step_off + the command's step
static int step_off = 0;
static int last_token = 0;  // the last step's argmax (a second call's tok0)
static std::atomic<int> qkv_mismatch{0};

static std::string key(const char *a, int s, int l) {
  return std::string(a) + "_" + std::to_string(s) + "_" + std::to_string(l);
}

static void load_all(const std::string &dir) {
  D_.dir = dir;
  std::ifstream f(dir + "/dims.txt");
  std::string k;
  long long v;
  while (f >> k >> v) D_.dim[k] = v;
  L = D_["L"], D = D_["D"], FF = D_["FF"], NH = D_["NH"], KV = D_["KV"], HD = D_["HD"];
  GQ = D_["GQ"], V = D_["V"], P = D_["P"], E = D_["E"], QKV = D_["QKV"];
  NSTEPS = D_["NSTEPS"], AFRAMES = D_["AFRAMES"];
  D_.emb = D_.load<int8_t>("emb_codes.i8", (size_t)V * D);
  D_.emb_m = D_.load<uint16_t>("emb_m.u16", V);
  D_.emb_e = D_.load<int8_t>("emb_e.i8", V);
  D_.gain = D_.load<float>("gain.f32", (size_t)(2 * L + 1) * D);
  D_.rope = D_.load<float>("rope.f32", (size_t)D_["MAXPOS"] * HD);
  D_.sigma = D_.load<float>("sigma.f32", (size_t)L * KV);
  D_.forced = D_.load<int32_t>("forced.i32", NSTEPS);
  D_.exp2 = D_.load<int64_t>("exp2.i64", 64);
  const char *ms[4] = {"qkv", "o", "gu", "down"};
  const long long rows[4] = {QKV, D, 2 * FF, D}, din[4] = {D, NH * HD, D, FF};
  for (int l = 0; l < L; l++)
    for (int i = 0; i < 4; i++) {
      const std::string n = std::string(ms[i]) + std::to_string(l);
      D_.w[n] = D_.load<int8_t>("w_" + n + ".i8", rows[i] * din[i]);
      D_.m[n] = D_.load<uint16_t>("m_" + n + ".u16", rows[i] * din[i] / 32);
      D_.e[n] = D_.load<int8_t>("e_" + n + ".i8", rows[i]);
    }
  D_.w["head"] = D_.load<int8_t>("head_hi.i8", (size_t)V * D);
  D_.head_lo = D_.load<uint8_t>("head_lo.u8", (size_t)V * D);
  D_.m["head"] = D_.load<uint16_t>("m_head.u16", V);
  D_.e["head"] = D_.load<int8_t>("e_head.i8", V);
  for (int k = 0; k < P; k++) {
    std::ifstream f(dir + "/img_w_port" + std::to_string(k) + ".bin", std::ios::binary);
    D_.wport.emplace_back((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  }
  const int n0 = D_["N0"];
  for (int l = 0; l < L; l++)
    for (int j = 0; j < KV; j++) {
      D_.hk.push_back(D_.load<int8_t>(key("hk", l, j) + ".i8", (size_t)n0 * HD));
      D_.hv.push_back(D_.load<int8_t>(key("hv", l, j) + ".i8", (size_t)n0 * HD));
      D_.hsv.push_back(D_.load<uint16_t>(key("hsv", l, j) + ".u16", n0));
    }
}

// .. stand-ins ..............................................................................
static void e_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<erow_t> &row,
                 hls::stream<u32w_t> &tokin) {
  uint64_t n = 0;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(21, 0, 15, 0, n));
      return;
    }
    const int t = (c.flags & 8) ? D_.forced[step_off + (int)c.step] : (int)c.arg0;
    erow_t h = 0;
    h(15, 0) = D_.emb_m[t];
    h(23, 16) = (uint8_t)D_.emb_e[t];
    row.write(h);
    for (int wi = 0; wi < D / 32; wi++) {
      erow_t w = 0;
      for (int i = 0; i < 32; i++) w(8 * i + 7, 8 * i) = (uint8_t)D_.emb[(size_t)t * D + wi * 32 + i];
      w[EMB_HDR_W] = wi == D / 32 - 1;
      row.write(w);
    }
    tokin.write(t);
    n++;
    done.write(tok(21, 0, c.phase, c.layer, 0));
  }
}

static void kt_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<u32w_t> &kt) {
  uint64_t n = 0;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(22, 0, 15, 0, n));
      return;
    }
    kt.write((uint32_t)c.arg0);  // stand-in: the layer's kvtab entries (d_qkv replays)
    n++;
    done.write(tok(22, 0, c.phase, c.layer, 0));
  }
}

static void row_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &out,
                   byte_t unit, bool rope) {
  uint64_t n = 0;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(unit, 0, 15, 0, n));
      return;
    }
    const int len = c.arg1;
    const float *src = rope ? &D_.rope[(size_t)c.arg0 * HD] : &D_.gain[(size_t)c.arg0 * D];
    for (int wi = 0; wi < (len + W_E - 1) / W_E; wi++) out.write(vec_of(src, len, wi));
    n++;
    done.write(tok(unit, 0, c.phase, c.layer, 0));
  }
}

static void w_rd(hls::stream<g_word_t> &cmd, hls::stream<wb_t> &wb, int port = -1) {
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) return;
    for (uint32_t i = 0; i < (uint32_t)c.arg1; i++) {
      wb_t b = i;  // the packed image's beat when the port is known, else its index
      if (port >= 0)
        for (int q = 0; q < 32; q++)
          b(8 * q + 7, 8 * q) = D_.wport[port][32 * ((size_t)c.arg0 + i) + q];
      b[256] = i + 1 == (uint32_t)c.arg1;
      wb.write(b);
    }
  }
}

static int env_int(const char *k) {
  const char *v = getenv(k);
  return v ? atoi(v) : -1;
}

static void lin4(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<xq_t> &xq,
                 std::vector<hls::stream<wb_t>> &wb, hls::stream<acc_t> &acc) {
  std::vector<int> x;
  int z = 0, site = -1;
  std::vector<uint64_t> beats(P, 0);
  uint64_t ncmd = 0;  // commands run since the previous END (the one END token's value)
  int first_st = 0;   // the call's first nonzero status (its status)
  const char *ms[5] = {"qkv", "o", "gu", "down", "head"};
  const long long rows[5] = {QKV, D, 2 * FF, D, V}, din[5] = {D, NH * HD, D, FF, D};
  const char *pbk[5] = {"PB_qkv", "PB_o", "PB_gu", "PB_down", "PB_head"};
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(5, (byte_t)first_st, 15, 0, ncmd));  // one token (kernel edc092d)
      return;
    }
    ncmd++;
    if (c.opcode == 1) {  // LOADX
      const xq_t h = xq.read();
      z = (int)(uint8_t)h(39, 32), site = (int)(uint16_t)h(63, 48);
      const int n = (int)(uint32_t)h(95, 64);
      x.assign(n, 0);
      for (int wi = 0; wi < (n + 31) / 32; wi++) {
        const xq_t w = xq.read();
        for (int i = 0; i < 32 && wi * 32 + i < n; i++) x[wi * 32 + i] = (int)(uint8_t)w(8 * i + 7, 8 * i);
      }
      done.write(tok(5, 0, c.phase, c.layer, 0));
      continue;
    }
    const int mi = c.arg0;
    static int runs = 0;
    bool bad = site != mi || runs++ == env_int("SIM_PLANT_LIN");
    for (int k = 0; k < P; k++) {
      uint64_t nb = 0;
      for (;;) {
        const wb_t b = wb[k].read();
        nb++;
        if (b[256] == 1) break;
      }
      beats[k] += nb;
      bad = bad || (long long)nb != D_[pbk[mi]];
    }
    const std::string n = mi == 4 ? std::string("head") : ms[mi] + std::to_string(c.layer);
    const auto &w = D_.w[n];
    const auto &mm = D_.m[n];
    const auto &ee = D_.e[n];
    for (long long r = 0; r < rows[mi]; r++) {
      int64_t a = 0;
      if (mi == 4) {
        for (long long cc = 0; cc < din[mi]; cc++)
          a += (int64_t)(16 * w[r * din[mi] + cc] + D_.head_lo[r * din[mi] + cc]) * (x[cc] - z);
        a *= mm[r];
      } else {
        for (long long g = 0; g < din[mi] / 32; g++) {
          int64_t s = 0;
          for (int cc = 0; cc < 32; cc++) s += (int64_t)w[r * din[mi] + g * 32 + cc] * (x[g * 32 + cc] - z);
          a += s * mm[r * (din[mi] / 32) + g];
        }
      }
      acc_t o = 0;
      o(47, 0) = (uint64_t)(bad ? 0 : a) & 0xFFFFFFFFFFFFull;
      o(55, 48) = (uint8_t)ee[r];
      o(63, 56) = mi;
      o(95, 64) = (uint32_t)r;
      o[ACC_LAST] = r == rows[mi] - 1;
      acc.write(o);
    }
    if (bad && !first_st) first_st = 2;
    done.write(tok(5, bad ? 2 : 0, c.phase, c.layer, rows[mi]));
  }
}

static void d_qkv(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<u32w_t> &kt,
                  hls::stream<vec_t> &qkv_r,
                  std::vector<hls::stream<wb_t>> &kvtok, std::vector<hls::stream<u32w_t>> &ack,
                  std::vector<hls::stream<beat_t>> &frame, hls::stream<fb_t> &asig,
                  hls::stream<beat_t> &pr_q) {
  uint64_t n = 0;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(9, 0, 15, 0, n));
      return;
    }
    const int s = step_off + (int)c.step, l = c.layer;
    bool bad = (int)(uint32_t)kt.read() != l;
    const auto y = D_.load<uint32_t>(key("tr_y", s, l) + ".f32", QKV);
    const auto kc = D_.load<int8_t>(key("tr_kc", s, l) + ".i8", KV * HD);
    const auto vc = D_.load<int8_t>(key("tr_vc", s, l) + ".i8", KV * HD);
    const auto sv = D_.load<uint16_t>(key("tr_sv", s, l) + ".u16", KV);
    const auto qc = D_.load<int8_t>(key("tr_qc", s, l) + ".i8", KV * GQ * HD);
    const auto kq = D_.load<uint16_t>(key("tr_kq", s, l) + ".u16", KV);
    const auto kf = D_.load<int8_t>(key("tr_kf", s, l) + ".i8", KV);
    for (int wi = 0; wi < QKV / W_E; wi++) {
      const vec_t w = qkv_r.read();
      for (int i = 0; i < W_E; i++) bad = bad || (uint32_t)w(32 * i + 31, 32 * i) != y[wi * W_E + i];
    }
    if (bad) qkv_mismatch++;
    const int cw = (HD + 31) / 32;
    for (int j = 0; j < KV; j++) {
      wb_t h = 0;
      h(31, 24) = j;  // the KV head (the stand-in appender's instance)
      h(55, 40) = sv[j];
      h(63, 56) = l;
      h(95, 64) = (uint32_t)c.step;  // the call's step, as the command carries it
      kvtok[j].write(h);
      for (int part = 0; part < 2; part++)
        for (int wi = 0; wi < cw; wi++) {
          wb_t w = 0;
          for (int i = 0; i < 32 && wi * 32 + i < HD; i++)
            w(8 * i + 7, 8 * i) = (uint8_t)(part ? vc : kc)[j * HD + wi * 32 + i];
          kvtok[j].write(w);
        }
      wb_t last = 0;
      last[256] = 1;
      kvtok[j].write(last);
    }
    for (int j = 0; j < KV; j++) ack[j].read();
    for (int j = 0; j < KV; j++) {
      beat_t h = 0;
      h(15, 0) = kq[j];
      h(23, 16) = (uint8_t)kf[j];
      h(31, 24) = l;
      h(39, 32) = j;
      frame[j % E].write(h);
      frame[j % E].write(beat_t(0));
      const int nq = GQ * HD;
      for (int wi = 0; wi < (nq + 31) / 32; wi++) {
        beat_t w = 0;
        for (int i = 0; i < 32 && wi * 32 + i < nq; i++) w(8 * i + 7, 8 * i) = (uint8_t)qc[j * nq + wi * 32 + i];
        w[256] = wi == (nq + 31) / 32 - 1;
        frame[j % E].write(w);
      }
      uint32_t sb;
      memcpy(&sb, &D_.sigma[l * KV + j], 4);
      asig.write(sb);
    }
    if (c.flags & FLAG_PROBE) {  // S31: a frame's codes, last on its final word
      const int nq = GQ * HD;
      for (int j = 0; j < KV; j++)
        for (int wi = 0; wi < (nq + 31) / 32; wi++) {
          beat_t w = 0;
          for (int i = 0; i < 32 && wi * 32 + i < nq; i++)
            w(8 * i + 7, 8 * i) = (uint8_t)qc[j * nq + wi * 32 + i];
          w[256] = wi == (nq + 31) / 32 - 1;
          pr_q.write(w);
        }
    }
    n++;
    done.write(tok(9, bad ? 2 : 0, c.phase, l, 0));
  }
}

static void kv_app(int j, hls::stream<g_word_t> &cmd, hls::stream<g_word_t> &done,
                   hls::stream<wb_t> &kvtok, hls::stream<u32w_t> &ack, hls::stream<u32w_t> &app_end) {
  uint64_t n = 0;
  const int cw = (HD + 31) / 32;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      done.write(tok(10, 0, 15, 0, n));
      app_end.write(1);
      return;
    }
    const wb_t h = kvtok.read();
    if (j < 0) j = (int)(uint8_t)h(31, 24);  // TAPA: the instance from the header
    const int l = (int)(uint8_t)h(63, 56);
    const bool bad = l != (int)c.layer || (uint32_t)h(95, 64) != (uint32_t)c.step;
    std::vector<int8_t> k(HD), v(HD);
    for (int part = 0; part < 2; part++)
      for (int wi = 0; wi < cw; wi++) {
        const wb_t w = kvtok.read();
        for (int i = 0; i < 32 && wi * 32 + i < HD; i++) (part ? v : k)[wi * 32 + i] = (int8_t)(uint8_t)w(8 * i + 7, 8 * i);
      }
    kvtok.read();  // the held sv beat word (last)
    if (!bad) {
      auto &hk = D_.hk[l * KV + j], &hv = D_.hv[l * KV + j];
      hk.insert(hk.end(), k.begin(), k.end());
      hv.insert(hv.end(), v.begin(), v.end());
      D_.hsv[l * KV + j].push_back((uint16_t)h(55, 40));
      n++;
    }
    ack.write(bad ? 5 : 0);
    done.write(tok(10, bad ? 2 : 0, c.phase, c.layer, 0));
  }
}

static void engine(int e, hls::stream<beat_t> &frame, hls::stream<beat_t> &aout,
                   hls::stream<u32w_t> &eoc) {
  for (int f = 0; f < AFRAMES; f++) {
    const beat_t h = frame.read();
    frame.read();
    const int64_t kq = (uint16_t)h(15, 0);
    const int kf = (int8_t)(uint8_t)h(23, 16);
    const int l = (uint8_t)h(31, 24), j = (uint8_t)h(39, 32);
    std::vector<int> q(GQ * HD);
    for (int wi = 0; wi < (GQ * HD + 31) / 32; wi++) {
      const beat_t w = frame.read();
      for (int i = 0; i < 32 && wi * 32 + i < GQ * HD; i++) q[wi * 32 + i] = (int8_t)(uint8_t)w(8 * i + 7, 8 * i);
    }
    const auto &hk = D_.hk[l * KV + j], &hv = D_.hv[l * KV + j];
    const auto &hsv = D_.hsv[l * KV + j];
    const size_t n = hsv.size();
    for (int g = 0; g < GQ; g++) {
      std::vector<int64_t> x(n);
      int64_t mx = INT64_MIN;
      for (size_t t = 0; t < n; t++) {
        int64_t dot = 0;
        for (int cc = 0; cc < HD; cc++) dot += (int64_t)q[g * HD + cc] * hk[t * HD + cc];
        x[t] = dot * kq;
        mx = x[t] > mx ? x[t] : mx;
      }
      std::vector<int64_t> acc(HD, 0);
      int64_t den = 0;
      for (size_t t = 0; t < n; t++) {
        const int64_t d = mx - x[t], ip = d >> kf, fp = d & ((1LL << kf) - 1);
        const int64_t idx = kf >= 6 ? fp >> (kf - 6) : fp << (6 - kf);
        const int64_t wgt = ip < 17 ? D_.exp2[idx] >> (ip < 62 ? ip : 62) : 0;
        den += wgt;
        for (int cc = 0; cc < HD; cc++) acc[cc] += wgt * hsv[t] * hv[t * HD + cc];
      }
      for (int b = 0; b < HD / 4; b++) {
        beat_t w = 0;
        for (int i = 0; i < 4; i++) w(64 * i + 63, 64 * i) = (uint64_t)acc[4 * b + i];
        aout.write(w);
      }
      beat_t w = 0;
      w(63, 0) = (e == 0 && f == env_int("SIM_PLANT_DEN")) ? (uint64_t)0 : (uint64_t)den;
      w[256] = g == GQ - 1;
      aout.write(w);
    }
  }
  eoc.write(1);
}

static void memside(std::vector<hls::stream<u32w_t>> &eoc, std::vector<hls::stream<u32w_t>> &app_end,
                    hls::stream<g_word_t> *rdone, hls::stream<g_word_t> *mdone) {
  for (int e = 0; e < E; e++) eoc[e].read();
  // one stand-in for E rmux and N_KV memory tasks, which run side by side: their END
  // tokens are written interleaved, counter by counter (one task's five in a row would
  // stall on a depth-2 FIFO while the merge waits for the next port: a deadlock the
  // threaded kernel's watchdog found)
  for (int c = 0; c < 3; c++)  // attn_rmux's three counters (3.9; counter 0 unchecked)
    for (int e = 0; e < E; e++) rdone[e].write(tok(13, 0, 15, c, c == 1 ? AFRAMES : 0));
  for (int j = 0; j < KV; j++) app_end[j].read();
  for (int c = 0; c < 5; c++)  // kv_mem's five counters
    for (int j = 0; j < KV; j++) mdone[j].write(tok(11, 0, 15, c, 0));
}

static void d_probe(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<u32w_t> &tokin,
                    hls::stream<vec_t> &pr_h, hls::stream<xq_t> &pr_tap, hls::stream<beat_t> &pr_q,
                    hls::stream<tok_t> &pr_tok, const std::string &path) {
  FILE *f = fopen(path.c_str(), step_off ? "a" : "w");
  uint64_t bytes = 0;
  for (;;) {
    const cmd_s c = cmd_fields(cmd.read());
    if (c.opcode == OP_END) {
      fclose(f);
      done.write(tok(17, 0, 15, 0, bytes));
      return;
    }
    const unsigned s = step_off + c.step, l = c.layer;
    if (c.opcode == 1) {
      fprintf(f, "tokin %u %u\n", s, (unsigned)tokin.read());
    } else if (c.opcode == 2) {
      fprintf(f, "block_in %u %u", s, (unsigned)c.arg0);
      for (;;) {
        const vec_t w = pr_h.read();
        for (int i = 0; i < W_E; i++) fprintf(f, " %08x", (unsigned)w(32 * i + 31, 32 * i));
        bytes += 4 * W_E;
        if (w[VEC_W] == 1) break;
      }
      fprintf(f, "\n");
    } else if (c.opcode == 3) {
      const xq_t h = pr_tap.read();
      const int n = (int)(uint32_t)h(95, 64);
      fprintf(f, "tap %u %u %u %u", s, l, (unsigned)c.arg0, (unsigned)(uint8_t)h(39, 32));
      for (int wi = 0;; wi++) {
        const xq_t w = pr_tap.read();
        for (int i = 0; i < 32 && wi * 32 + i < n; i++) fprintf(f, " %u", (unsigned)(uint8_t)w(8 * i + 7, 8 * i));
        bytes += 32;
        if (w[256] == 1) break;
      }
      fprintf(f, "\n");
    } else if (c.opcode == 4) {
      fprintf(f, "qcodes %u %u", s, (unsigned)c.arg0);
      for (int j = 0; j < KV; j++)  // N_KV frames (S31), each to its last
        for (;;) {
          const beat_t w = pr_q.read();
          for (int i = 0; i < 32; i++) fprintf(f, " %d", (int)(int8_t)(uint8_t)w(8 * i + 7, 8 * i));
          bytes += 32;
          if (w[256] == 1) break;
        }
      fprintf(f, "\n");
    } else {
      const tok_t w = pr_tok.read();
      last_token = (int)(uint32_t)w(31, 0);
      fprintf(f, "token %u %u %08x %u %08x %u\n", s, (unsigned)w(31, 0), (unsigned)w(63, 32),
              (unsigned)w(95, 64), (unsigned)w(127, 96), (unsigned)w(159, 128));
      bytes += 32;
    }
    done.write(tok(17, 0, c.phase, c.layer, 0));
  }
}

#endif
