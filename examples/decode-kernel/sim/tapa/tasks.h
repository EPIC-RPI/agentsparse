// The kernel's tasks as TAPA tasks (sim/tapa/): each wrapper binds hls::stream proxies
// (sim/tapa/hls_compat.h) to its TAPA channel ends and calls the task's core unchanged:
// dk_seq (hw/seq/dk_seq.h), this study's
// glue and d_embed/d_anorm, and the stand-ins (sim/kernel_parts.h). The bus demux and
// merge and the top are generated from the command table (gen_dk_top.py).
#ifndef DK_TAPA_TASKS_H
#define DK_TAPA_TASKS_H
#include "dk_words.h"  // the element tasks' words (not dk_elem.h: its Vitis tops share the tasks' names)
#include "dk_fp.h"
#include <functional>
#include <string>
#include <vector>

#include "dk_seq.h"
#include "kernel_parts.h"

template <typename T>
using IS = tapa::istream<T>;
template <typename T>
using OS = tapa::ostream<T>;

// dk-mem's TAPA tasks (sim/tapa/mem_tasks.cpp; renamed dkm_<task>), real in this graph
using m128 = ap_uint<128>;
using m256 = ap_uint<256>;
using m257 = ap_uint<257>;
using m513 = ap_uint<513>;
void dkm_w_rd(tapa::istream<m128> &cmd, tapa::async_mmap<m256> &mem, tapa::ostream<m257> &wb);
void dkm_g_rd(tapa::istream<m128> &cmd, tapa::ostream<m128> &done, tapa::async_mmap<m256> &mem,
              tapa::ostream<m513> &gain);
void dkm_r_rd(tapa::istream<m128> &cmd, tapa::ostream<m128> &done, tapa::async_mmap<m256> &mem,
              tapa::ostream<m513> &rope);
void dkm_e_rd(tapa::istream<m128> &cmd, tapa::ostream<m128> &done, tapa::ostream<m257> &row,
              tapa::ostream<ap_uint<32>> &tokin, tapa::async_mmap<m256> &emb,
              tapa::async_mmap<ap_uint<32>> &tok);

// dk-elem's eight element tasks, its own TAPA tasks (tapa/dk_elem_tasks.h, compiled
// in sim/tapa/elem_tasks.cpp on Vitis' hls::stream), real in this graph
void d_state(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &emb_h, tapa::istream<vec_t> &y_res, tapa::ostream<vec_t> &h, tapa::ostream<vec_t> &pr_h);
void d_norm(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &h, tapa::istream<vec_t> &gain, tapa::ostream<vec_t> &nq);
void d_quant(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &nq, tapa::istream<vec_t> &aq, tapa::istream<vec_t> &mh, tapa::ostream<xq_t> &xq, tapa::ostream<xs_t> &xs, tapa::ostream<xq_t> &pr_tap);
void d_rscale(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<xs_t> &xs, tapa::istream<acc_t> &acc, tapa::ostream<vec_t> &y_qkv, tapa::ostream<vec_t> &y_res, tapa::ostream<vec_t> &y_gu, tapa::ostream<vec_t> &y_logit);
void d_rope(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &rope_tab, tapa::istream<vec_t> &y_qkv, tapa::ostream<vec_t> &qkv_r);
void d_swiglu(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &y_gu, tapa::ostream<vec_t> &mq);
void d_argmax(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &y_logit, tapa::ostream<tok_t> &pr_tok);
void d_had(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &mq, tapa::ostream<vec_t> &mh);

void dkm_p_wr(tapa::istream<m128> &cmd, tapa::ostream<m128> &done, tapa::istream<m513> &pr_h,
              tapa::istream<m257> &pr_tap, tapa::istream<m257> &pr_q,
              tapa::istream<ap_uint<256>> &pr_tok, tapa::istream<ap_uint<32>> &pr_tokin,
              tapa::async_mmap<m256> &dump, uint32_t probe);

// the host's watchdog (host.cpp): every channel of dk_top, so that a call that stops moving
// ends the run with the channels still holding words named (a hang is a failure)
struct dk_watch_t {
  std::string name;
  std::function<bool()> empty, full;
};
static std::vector<dk_watch_t> dk_watch;
template <class S>
static void dk_watch_add(const char *n, S &s) {
  dk_watch.push_back({n, [&s] { return s.empty(); }, [&s] { return s.full(); }});
}
template <class S>
static void dk_watch_arr(const char *n, S &s, int k) {
  for (int i = 0; i < k; i++)
    dk_watch.push_back({std::string(n) + "[" + std::to_string(i) + "]",
                        [&s, i] { return s[i].empty(); }, [&s, i] { return s[i].full(); }});
}

#define P_(T, n) \
  hls::stream<T> n; \
  n.bind(n##_s)

static uint64_t stat_mem[SQ_N_WORDS];
// every token dk_seq read from its done bus, in order (simulation only): the host writes
// them to done.txt, and sim/check_sim.py checks what nothing in the kernel reads (lin4
// RUN's row count in the token's value, contract 2.3; a review)
static std::vector<ap_uint<136>> done_trace;
static std::string probe_path;

void T_seq(uint32_t n_steps, uint32_t pos0, uint32_t tok0, uint32_t mode, uint32_t probe,
           uint32_t eos, uint32_t af, uint32_t ad, uint32_t cap, uint32_t hq0, uint32_t hq1,
           uint32_t hq2, uint32_t hq3, OS<bus_t> &cmd_s, IS<bus_t> &done_s,
           OS<stat_t> &stat_s) {
  P_(bus_t, cmd);
  P_(bus_t, done);
  P_(stat_t, stat);
  done.tap = [](const bus_t &t) { done_trace.push_back(t); };  // simulation only
  seq_trip_clock clk;  // no K_seq_clk in the stand-in graph: the clock words count reads
  seq_task(n_steps, pos0, tok0, mode, probe, eos, af, ad, cap, hq0, hq1, hq2, hq3, cmd, done, stat,
           clk, clk);
}
void T_st(IS<stat_t> &in_s) {
  P_(stat_t, in);
  st_wr(in, stat_mem);
}
void T_erd(IS<cmd_t> &c_s, OS<done_t> &d_s, OS<erow_t> &row_s, OS<u32w_t> &tokin_s) {
  P_(cmd_t, c); P_(done_t, d); P_(erow_t, row); P_(u32w_t, tokin);
  e_rd(c, d, row, tokin);
}
void T_embed(IS<cmd_t> &c_s, OS<done_t> &d_s, IS<erow_t> &row_s, OS<vec_t> &h_s) {
  P_(cmd_t, c); P_(done_t, d); P_(erow_t, row); P_(vec_t, h);
  embed_task(c, d, row, h);
}
void T_grd(IS<cmd_t> &c_s, OS<done_t> &d_s, OS<vec_t> &o_s) {
  P_(cmd_t, c); P_(done_t, d); P_(vec_t, o);
  row_rd(c, d, o, 18, false);
}
void T_rrd(IS<cmd_t> &c_s, OS<done_t> &d_s, OS<vec_t> &o_s) {
  P_(cmd_t, c); P_(done_t, d); P_(vec_t, o);
  row_rd(c, d, o, 19, true);
}
void T_ktrd(IS<cmd_t> &c_s, OS<done_t> &d_s, OS<u32w_t> &o_s) {
  P_(cmd_t, c); P_(done_t, d); P_(u32w_t, o);
  kt_rd(c, d, o);
}
template <int N>
void T_fan(IS<cmd_t> &c_s, tapa::ostreams<cmd_t, N> &o_s) {
  P_(cmd_t, c);
  hls::stream<cmd_t> o[N];
  for (int i = 0; i < N; i++) o[i].bind(o_s[i]);
  cmd_fan<N>(c, o);
}
void T_wrd(IS<cmd_t> &c_s, OS<wb_t> &w_s) {
  P_(cmd_t, c); P_(wb_t, w);
  w_rd(c, w);
}
void T_lin4(IS<cmd_t> &c_s, OS<done_t> &d_s, IS<xq_t> &xq_s, tapa::istreams<wb_t, SQ_P> &wb_s,
            OS<acc_t> &acc_s) {
  P_(cmd_t, c); P_(done_t, d); P_(xq_t, xq); P_(acc_t, acc);
  std::vector<hls::stream<wb_t>> wb(SQ_P);
  for (int k = 0; k < SQ_P; k++) wb[k].bind(wb_s[k]);
  lin4(c, d, xq, wb, acc);
}
void T_qkv(IS<cmd_t> &c_s, OS<done_t> &d_s, IS<u32w_t> &kt_s, IS<vec_t> &q_s,
           tapa::ostreams<wb_t, SQ_N_KV> &tok_s, tapa::istreams<u32w_t, SQ_N_KV> &ack_s,
           tapa::ostreams<beat_t, SQ_E> &fr_s, OS<fb_t> &sig_s, OS<beat_t> &prq_s) {
  P_(cmd_t, c); P_(done_t, d); P_(u32w_t, kt); P_(vec_t, q); P_(fb_t, sig); P_(beat_t, prq);
  std::vector<hls::stream<wb_t>> tok(SQ_N_KV);
  std::vector<hls::stream<u32w_t>> ack(SQ_N_KV);
  std::vector<hls::stream<beat_t>> fr(SQ_E);
  for (int j = 0; j < SQ_N_KV; j++) tok[j].bind(tok_s[j]), ack[j].bind(ack_s[j]);
  for (int e = 0; e < SQ_E; e++) fr[e].bind(fr_s[e]);
  d_qkv(c, d, kt, q, tok, ack, fr, sig, prq);
}
void T_app(IS<cmd_t> &c_s, OS<done_t> &d_s, IS<wb_t> &tok_s, OS<u32w_t> &ack_s,
           OS<u32w_t> &end_s) {
  P_(cmd_t, c); P_(done_t, d); P_(wb_t, tok); P_(u32w_t, ack); P_(u32w_t, end);
  kv_app(-1, c, d, tok, ack, end);
}
template <int N, int R>
void T_mrg(tapa::istreams<done_t, N> &i_s, OS<done_t> &o_s) {
  P_(done_t, o);
  hls::stream<done_t> i[N];
  for (int k = 0; k < N; k++) i[k].bind(i_s[k]);
  done_mrg<N, R>(i, o);
}
template <int N, int R>
void T_scan(tapa::istreams<done_t, N> &i_s, OS<done_t> &o_s) {
  P_(done_t, o);
  hls::stream<done_t> i[N];
  for (int k = 0; k < N; k++) i[k].bind(i_s[k]);
  done_scan<N, R>(i, o);
}
void T_engine(IS<beat_t> &f_s, OS<beat_t> &a_s, OS<u32w_t> &e_s) {
  P_(beat_t, f); P_(beat_t, a); P_(u32w_t, e);
  engine(-1, f, a, e);
}
void T_memside(tapa::istreams<u32w_t, SQ_E> &eoc_s, tapa::istreams<u32w_t, SQ_N_KV> &end_s,
               tapa::ostreams<done_t, SQ_E> &rd_s, tapa::ostreams<done_t, SQ_N_KV> &md_s) {
  std::vector<hls::stream<u32w_t>> eoc(SQ_E), end(SQ_N_KV);
  hls::stream<done_t> rd[SQ_E], md[SQ_N_KV];
  for (int e = 0; e < SQ_E; e++) eoc[e].bind(eoc_s[e]), rd[e].bind(rd_s[e]);
  for (int j = 0; j < SQ_N_KV; j++) end[j].bind(end_s[j]), md[j].bind(md_s[j]);
  memside(eoc, end, rd, md);
}
void T_anorm(IS<cmd_t> &c_s, OS<done_t> &d_s, tapa::istreams<beat_t, SQ_E> &a_s,
             IS<fb_t> &s_s, OS<vec_t> &o_s) {
  P_(cmd_t, c); P_(done_t, d); P_(fb_t, s); P_(vec_t, o);
  hls::stream<beat_t> a[SQ_E];
  for (int e = 0; e < SQ_E; e++) a[e].bind(a_s[e]);
  anorm_task<SQ_E, SQ_N_KV>(c, d, a, s, o);
}
void T_probe(IS<cmd_t> &c_s, OS<done_t> &d_s, IS<u32w_t> &tk_s, IS<vec_t> &h_s,
             IS<xq_t> &tap_s, IS<beat_t> &q_s, IS<tok_t> &tok_s) {
  P_(cmd_t, c); P_(done_t, d); P_(u32w_t, tk); P_(vec_t, h); P_(xq_t, tap); P_(beat_t, q);
  P_(tok_t, tok);
  d_probe(c, d, tk, h, tap, q, tok, probe_path);
}
#endif
