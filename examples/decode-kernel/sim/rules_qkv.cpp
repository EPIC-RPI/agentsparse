// The kernel's rule-vector mode for the attention quantisers (framework
// docs/system-check.md, "The rounding rule at exact halves"): the stages of dk-qkv's
// d_qkv that quantise (since its head_pass, pass 1 for k_quant and pass 2 for
// v_quant and q_quant, and head_scale for sv_quant; vendored at the pin, compiled
// unchanged), called for one KV head as quant_heads calls them, with rows and
// table entries chosen so that every product before the rounding is an exact half at scale
// 1: keys k + 1/2 with inv_s_k = 1; values and queries k + 1/2 beside one 127.0 (the
// frame's maximum, so kq = 127 recip(127) = 1) with s_k = 1; sv = inv_sigma = k + 1/2 with
// an all-zero value row (s_v = 1). The stages are called directly, not through the task's
// streams (the task needs its kvtab frame, acknowledgements and frames around them).
// Prints "<quantiser> <half> <code>" lines for sim/write_rundir.py.
//
//   rules_qkv L > rules_qkv.txt
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "dk_qkv.h"
#include "d_qkv.h"

using namespace dkq;

static fb_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

// head j's S16 words (W_E rows a word, no last flag) for head_pass's reads
struct head_words {
  vec_t w[HEAD_ROWS / W_E];
  int i = 0;
  vec_t read() { return w[i++]; }
};

// KV head j of the frame y through d_qkv's quantisers as quant_heads runs them: pass 1 of j
// (the key codes; the scaled queries and the values kept), head_scale (sv, the multipliers),
// then pass 2 of j (the query and value codes) as the next head's trip runs it. Returns nf.
static bool run_head(const fb_t y[QKV_ROWS], const qkv_tab &tab, int j, qkv_out &out) {
  static head_words s;
  static qkv_buf b;
  s.i = 0;
  for (int w = 0; w < HEAD_ROWS / W_E; w++) {
    vec_t v = 0;
    for (int l = 0; l < W_E; l++) v(32 * l + 31, 32 * l) = y[j * HEAD_ROWS + w * W_E + l];
    s.w[w] = v;
  }
  qkv_rd rd = {0, false, false};
  qkv_hd h = {0, 0, 0, 0, false, false};
  bool nf = false;
  fb_t aq = 0, av = 0;
  head_pass(s, tab, (uint16_t)j, true, false, h, b, rd, out, aq, av, nf);
  h.aq = aq;
  h.av = av;
  head_scale(tab, (uint16_t)j, h, out, nf);
  fb_t aq2 = 0, av2 = 0;
  head_pass(s, tab, (uint16_t)(j + 1), false, true, h, b, rd, out, aq2, av2, nf);
  return nf;
}

int main(int argc, char **argv) {
  const int layers = argc > 1 ? atoi(argv[1]) : 1;
  static fb_t y[QKV_ROWS];
  static qkv_tab tab;
  static qkv_out out;
  const fb_t one = bits(1.0f);
  std::vector<float> halves;  // the symmetric int8 quantisers' standard vector
  for (int k = -127; k < 127; k++) halves.push_back(k + 0.5f);
  for (int l = 0; l < layers; l++)
    for (int j = 0; j < N_KV; j++) {
      const uint32_t q0 = j * HEAD_ROWS, k0 = q0 + QN, v0 = k0 + HEAD_DIM;
      for (int c = 0; c < HEAD_DIM; c++) tab.s_k[j][c] = tab.inv_s_k[j][c] = one;
      tab.inv_sigma[j] = one;
      // keys, HEAD_DIM a call; values, HEAD_DIM - 1 a call beside the 127.0
      for (size_t at = 0; at < halves.size(); at += HEAD_DIM - 1) {
        for (int i = 0; i < QKV_ROWS; i++) y[i] = 0;
        for (int c = 0; c < HEAD_DIM - 1; c++) {
          const float h = at + c < halves.size() ? halves[at + c] : 0.0f;
          y[k0 + c] = bits(h);
          y[v0 + c] = bits(h);
        }
        y[v0 + HEAD_DIM - 1] = bits(127.0f);
        if (run_head(y, tab, j, out)) return 1;
        for (int c = 0; c < HEAD_DIM - 1 && at + c < halves.size(); c++) {
          printf("k_quant %.1f %d\n", halves[at + c], (int)out.kc[j][c]);
          printf("v_quant %.1f %d\n", halves[at + c], (int)out.vc[j][c]);
        }
      }
      // sv: 4,096 halves spread over 1 .. 65535 (the framework's standard vector spacing)
      for (int i = 0; i < QKV_ROWS; i++) y[i] = 0;
      for (int i = 0; i < 4096; i++) {
        const long k = 1 + (long)((65533.0 * i) / 4095.0 + 0.5);
        tab.inv_sigma[j] = bits((float)k + 0.5f);
        if (run_head(y, tab, j, out)) return 1;
        printf("sv_quant %ld.5 %u\n", k, (unsigned)out.sv[j]);
      }
      tab.inv_sigma[j] = one;
      // queries: QN a frame, the 127.0 last
      for (size_t at = 0; at < halves.size(); at += QN - 1) {
        for (int i = 0; i < QKV_ROWS; i++) y[i] = 0;
        for (int c = 0; c < QN - 1; c++)
          y[q0 + c] = bits(at + c < halves.size() ? halves[at + c] : 0.0f);
        y[q0 + QN - 1] = bits(127.0f);
        run_head(y, tab, j, out);  // its nf also covers kappa, which is not a quantiser here
        for (int c = 0; c < QN - 1 && at + c < halves.size(); c++)
          printf("q_quant %.1f %d\n", halves[at + c], (int)out.qc[j][c]);
      }
    }
  return 0;
}
