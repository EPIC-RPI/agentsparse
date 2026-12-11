// dk_top, the decode kernel as one TAPA program: the source `tapa compile` builds the
// hardware from and, unchanged, the source of TAPA's software simulation (sim/tapa/run.sh
// builds both from this file; the host is host.cpp, a unit of its own). Every task here is
// the real unit: nothing in this file is a stand-in.
//
//   this study                dk_seq (hw/seq/dk_seq.h) and its clock K_seq_clk, the bus demux and merge, the command
//                             fans, the done merges, the stat writer (hw/glue/glue.h),
//                             d_embed and d_anorm (hw/glue/d_small.h)
//   dk-elem (vendored)  d_state, d_norm, d_quant, d_rscale, d_rope, d_swiglu, d_had,
//                             d_argmax: its cores, with its own one-line task bodies
//                             repeated here (its tapa/dk_elem_tasks.h cannot be included
//                             beside dk-mem's: a framework limitation noted by the study)
//   dk-qkv (vendored)   d_qkv
//   dk-mem (vendored)   e_rd, g_rd, r_rd, t_rd, w_rd[k], kv_app[j], kv_mem[j],
//                             attn_rmux[e], p_wr: its tapa/dk_mem_tasks.h as it is; in the
//                             32-master configurations (toy-Dm, l1b) the small-buffer
//                             masters sb_rd, sb_rw and the *_sb client forms instead
//   dk-attn (export)    attn_task[e]: attn_k's RTL (asp export rtl|cmodel --wrap tapa,
//                             the placeholder form: Verilated in software simulation, an
//                             HLS placeholder that asp export pack replaces by the RTL)
//   lin4 (export)       l4_eng_task: the linear engine's RTL, the same way, detached
//
// One translation unit (tapa compile takes one file). dk-mem keeps its cores in
// namespace dkm; dk-elem's, dk-qkv's and this study's are included inside
// namespace dke here, because their helpers (cmd_fields, done_word) have dk-mem's names and
// argument types. The parameters of all four studies at the configuration are one merged
// params.h beside the generated top (hw/tapa/gen/kernel_<config>/, both written by
// gen_dk_top.py, which refuses a name two studies give different values): the one include
// directory that selects the configuration.
#include <cstdint>
#include <utility>

#include <ap_int.h>
#include <hls_stream.h>
#include <tapa.h>

#include "dk_mem_tasks.h"  // defines HLS_INT, HLS_UINT, HLS_UNROLL for every core below

#define GL_NB_READ(s, v) (s).try_read(v)
#define GL_NB_WRITE(s, v) (s).try_write(v)
namespace dke {
#include "d_argmax.h"
#include "d_had.h"
#include "d_norm.h"
#include "d_quant.h"
#include "d_rope.h"
#include "d_rscale.h"
#include "d_state.h"
#include "d_swiglu.h"
#if DK_HADQ
#include "d_hadq_io.h"  // dk-elem d_hadq: d_quant with site 3 fused to the Hadamard
#endif
#include "d_qkv.h"  // dk-qkv's core: namespace dkq (here dke::dkq)
#include "dk_seq.h"
#include "glue.h"
#include "d_small.h"
}  // namespace dke

using dke::acc_t;
using dke::bus_t;
using dke::cmd_t;
using dke::done_t;
using dke::erow_t;
using dke::dkq::kw_t;
using dke::stat_t;
using dke::tok_t;
using dke::vec_t;
using dke::dkq::w32_t;
using dke::xq_t;
using dke::xs_t;
typedef ap_uint<64> u64w_t;

#ifdef DK_SIM_TRACE
// Software simulation only: every token dk_seq reads from its done bus goes to the host's
// trace (host.cpp; sim/check_sim.py checks what nothing in the kernel reads).
void dk_done_trace(const ap_uint<136> &t);
// ... and every channel of the top is registered with the host's watchdog (host.cpp), which
// names the channels holding words when a call does not end.
#include <functional>
#include <string>
void dk_watch_reg(const std::string &name, std::function<bool()> empty, std::function<bool()> full);
#define DK_WATCH(s) dk_watch_reg(#s, [&s] { return s.empty(); }, [&s] { return s.full(); });
#define DK_WATCH_ARR(s, n)                                                                  \
  for (int i_ = 0; i_ < (n); i_++)                                                          \
    dk_watch_reg(std::string(#s) + "[" + std::to_string(i_) + "]",                          \
                 [&s, i_] { return s[i_].empty(); }, [&s, i_] { return s[i_].full(); });
struct done_tap_t {
  tapa::istream<bus_t> &s;
  bool empty() { return s.empty(); }
  bus_t read() {
    const bus_t t = s.read();
    dk_done_trace(t);
    return t;
  }
};
#endif

// .. this study's tasks ....................................................................
void K_seq(uint32_t n_steps, uint32_t pos0, uint32_t tok0, uint32_t mode, uint32_t probe,
           uint32_t eos, uint32_t attn_frames, uint32_t attn_dense, uint32_t kv_cap,
           uint32_t hq_f0, uint32_t hq_f1, uint32_t hq_f2, uint32_t hq_f3, tapa::ostream<bus_t> &cmd,
           tapa::istream<bus_t> &done, tapa::ostream<stat_t> &stat,
           tapa::istream<u64w_t> &clk_now, tapa::ostream<ap_uint<8>> &clk_stop) {
#ifdef DK_SIM_TRACE
  done_tap_t tap{done};
  dke::seq_task(n_steps, pos0, tok0, mode, probe, eos, attn_frames, attn_dense, kv_cap, hq_f0, hq_f1,
                hq_f2, hq_f3, cmd, tap, stat, clk_now, clk_stop);
#else
  dke::seq_task(n_steps, pos0, tok0, mode, probe, eos, attn_frames, attn_dense, kv_cap, hq_f0, hq_f1,
                hq_f2, hq_f3, cmd, done, stat, clk_now, clk_stop);
#endif
}
// The sequencer's time source: a cycle counter, read by K_seq without blocking,
// stopped by K_seq's last word of a call. Named K_seq_* so that the floorplan's rules for the
// sequencer place it beside K_seq.
void K_seq_clk(tapa::ostream<u64w_t> &now, tapa::istream<ap_uint<8>> &stop) {
  dke::clk_count(now, stop);
}
void K_demux(tapa::istream<bus_t> &in, tapa::ostreams<cmd_t, SQ_N_CMD> &out) {
  dke::cmd_demux<SQ_N_CMD>(in, out);
}
void K_merge(tapa::istreams<done_t, SQ_N_DONE> &in, tapa::ostream<bus_t> &out) {
  dke::done_merge<SQ_N_DONE>(in, out, dke::SQ_DP_ENDTOK, dke::SQ_DP_DRAIN);
}
void K_stat(tapa::istream<stat_t> &in, tapa::mmap<u64w_t> mem) { dke::st_wr(in, mem); }
// The 32-master map (kernel contract 3.10): dk_seq's status block through sb_rw, client 2.
void K_stat_sb(tapa::istream<stat_t> &in, tapa::ostream<dkm::sbw_t> &req,
               tapa::istream<dkm::sbw_t> &rsp) {
  dke::st_sb<SQ_N_WORDS>(in, req, rsp, SBB_STAT_BASE, SQ_STAT_MAGIC, UNIT_SB_RW);
}
void K_fan_w(tapa::istream<cmd_t> &in, tapa::ostreams<cmd_t, SQ_P> &out) {
  dke::cmd_fan<SQ_P>(in, out);
}
void K_fan_kv(tapa::istream<cmd_t> &in, tapa::ostreams<cmd_t, SQ_N_KV> &out) {
  dke::cmd_fan<SQ_N_KV>(in, out);
}
// .. the SLR0|1 crossing: one stream across for kv_tok and for the acks (the
// small-buffer masters' crossing is dk-mem's arbiter / server split). xa_*: above (beside d_qkv and the
// clients); xb_*: below (beside kv_app and sb_rd / sb_rw). glue.h has the arguments.
void xa_fan_app(tapa::istream<cmd_t> &in, tapa::ostream<cmd_t> &a, tapa::ostream<cmd_t> &b,
                tapa::ostream<cmd_t> &c) {
  dke::cmd_fan3(in, a, b, c);
}
void xb_fan_app(tapa::istream<cmd_t> &in, tapa::ostream<cmd_t> &a, tapa::ostream<cmd_t> &b,
                tapa::ostream<cmd_t> &c) {
  dke::cmd_fan3(in, a, b, c);
}
void xa_kvt_merge(tapa::istream<cmd_t> &cmd, tapa::istreams<kw_t, SQ_N_KV> &in,
                  tapa::ostream<kw_t> &out) {
  dke::kv_frames_merge<SQ_N_KV, 256>(cmd, in, out);
}
void xb_kvt_split(tapa::istream<cmd_t> &cmd, tapa::istream<kw_t> &in,
                  tapa::ostreams<kw_t, SQ_N_KV> &out) {
  dke::kv_frames_split<SQ_N_KV, 256>(cmd, in, out);
}
void xb_ack_merge(tapa::istream<cmd_t> &cmd, tapa::istreams<w32_t, SQ_N_KV> &in,
                  tapa::ostream<w32_t> &out) {
  dke::kv_frames_merge<SQ_N_KV, -1>(cmd, in, out);
}
void xa_ack_split(tapa::istream<cmd_t> &cmd, tapa::istream<w32_t> &in,
                  tapa::ostreams<w32_t, SQ_N_KV> &out) {
  dke::kv_frames_split<SQ_N_KV, -1>(cmd, in, out);
}
void K_mrg_app(tapa::istreams<done_t, SQ_N_KV> &in, tapa::ostream<done_t> &out) {
  dke::done_mrg<SQ_N_KV, 1>(in, out);
}
void K_scan_rmux(tapa::istreams<done_t, SQ_E> &in, tapa::ostream<done_t> &out) {
  dke::done_scan<SQ_E, 3>(in, out);
}
void K_scan_kvm(tapa::istreams<done_t, SQ_N_KV> &in, tapa::ostream<done_t> &out) {
  dke::done_scan<SQ_N_KV, 5>(in, out);
}
void d_embed(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
             tapa::istream<erow_t> &emb_row, tapa::ostream<vec_t> &emb_h) {
  dke::embed_task(cmd, done, emb_row, emb_h);
}
void d_anorm(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
             tapa::istreams<kw_t, SQ_E> &aout, tapa::istream<w32_t> &asig,
             tapa::ostream<vec_t> &aq) {
  dke::anorm_task<SQ_E, SQ_N_KV>(cmd, done, aout, asig, aq);
}

// .. dk-elem's tasks (the bodies of its tapa/dk_elem_tasks.h) .........................
void d_state(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
             tapa::istream<vec_t> &emb_h, tapa::istream<vec_t> &y_res,
             tapa::ostream<vec_t> &h, tapa::ostream<vec_t> &pr_h) {
  dke::state_task(cmd, done, emb_h, y_res, h, pr_h);
}
void d_norm(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &h,
            tapa::istream<vec_t> &gain, tapa::ostream<vec_t> &nq) {
  dke::norm_task(cmd, done, h, gain, nq);
}
// With HADQ (the generator's params.h) unit 4 is dk-elem's d_hadq: d_quant's sites 0, 1,
// 2, 4 bit for bit, site 3 the fixed-point Hadamard of S7 (third input: mq, not mh) fused
// with its quantiser, F in arg0[15:8].
void d_quant(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &nq,
             tapa::istream<vec_t> &aq, tapa::istream<vec_t> &mh, tapa::ostream<xq_t> &xq,
             tapa::ostream<xs_t> &xs, tapa::ostream<xq_t> &pr_tap) {
#if DK_HADQ
  dke::hadq_task(cmd, done, nq, aq, mh, xq, xs, pr_tap);
#else
  dke::quant_task(cmd, done, nq, aq, mh, xq, xs, pr_tap);
#endif
}
void d_rscale(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<xs_t> &xs,
              tapa::istream<acc_t> &acc, tapa::ostream<vec_t> &y_qkv,
              tapa::ostream<vec_t> &y_res, tapa::ostream<vec_t> &y_gu,
              tapa::ostream<vec_t> &y_logit) {
  dke::rscale_task(cmd, done, xs, acc, y_qkv, y_res, y_gu, y_logit);
}
void d_rope(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
            tapa::istream<vec_t> &rope_tab, tapa::istream<vec_t> &y_qkv,
            tapa::ostream<vec_t> &qkv_r) {
  dke::rope_task(cmd, done, rope_tab, y_qkv, qkv_r);
}
void d_swiglu(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
              tapa::istream<vec_t> &y_gu, tapa::ostream<vec_t> &mq) {
  dke::swiglu_task(cmd, done, y_gu, mq);
}
void d_argmax(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
              tapa::istream<vec_t> &y_logit, tapa::ostream<tok_t> &pr_tok) {
  dke::argmax_task(cmd, done, y_logit, pr_tok);
}
void d_had(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &mq,
           tapa::ostream<vec_t> &mh) {
  dke::had_task(cmd, done, mq, mh);
}

// .. dk-qkv's task ....................................................................
// Its core takes arrays of streams (`TOK kv_tok[N_KV]`). A tapa::ostreams is a class in
// software simulation and in tapacc's analysis, and an array of streams once Vitis HLS
// compiles the task; TAPA preprocesses the file before either, so no #if can tell them
// apart. qkv_call is overloaded instead: arrays go in as they are, a class as an array of
// its element handles (as dk-qkv's own tapa/dk_qkv_task.h does since 945cda6; its
// file is not included because its core sits inside namespace dke here, a framework limitation noted by the study).
template <typename S, std::size_t... I>
static auto qkv_handles(S &s, std::index_sequence<I...>) {
  using H = decltype(s[0]);
  struct A {
    H h[sizeof...(I)];
  };
  return A{{s[I]...}};
}
template <typename C, typename D, typename Q, typename K, typename T, typename A, typename F,
          typename S, typename P, int NK, int NE>
static void qkv_call(C &cmd, D &done, Q &qkv_r, K &kt, T (&tok)[NK], A (&ack)[NK], F (&frm)[NE],
                     S &asig, P &pr_q) {
  dke::dkq::qkv_task(cmd, done, qkv_r, kt, tok, ack, frm, asig, pr_q);
}
template <typename C, typename D, typename Q, typename K, typename T, typename A, typename F,
          typename S, typename P>
static void qkv_call(C &cmd, D &done, Q &qkv_r, K &kt, T &kv_tok, A &kv_ack, F &frame, S &asig,
                     P &pr_q) {
  auto tok = qkv_handles(kv_tok, std::make_index_sequence<N_KV>{});
  auto ack = qkv_handles(kv_ack, std::make_index_sequence<N_KV>{});
  auto frm = qkv_handles(frame, std::make_index_sequence<N_ENG>{});
  dke::dkq::qkv_task(cmd, done, qkv_r, kt, tok.h, ack.h, frm.h, asig, pr_q);
}
void d_qkv(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
           tapa::istream<vec_t> &qkv_r, tapa::istream<kw_t> &kvtab_rd,
           tapa::ostreams<kw_t, N_KV> &kv_tok, tapa::istreams<w32_t, N_KV> &kv_ack,
           tapa::ostreams<kw_t, N_ENG> &frame, tapa::ostream<w32_t> &asig,
           tapa::ostream<kw_t> &pr_q) {
  qkv_call(cmd, done, qkv_r, kvtab_rd, kv_tok, kv_ack, frame, asig, pr_q);
}

// .. the RTL units ..........................................................................
#include "attn_task_placeholder.h"
#ifdef DK_L4_SPLIT  // the split engine (lin4 kernel_tasks.md): four called tasks
#include "lin4_dec_placeholder.h"
#include "lin4_fork_placeholder.h"
#include "lin4_lane_placeholder.h"
#include "lin4_coll_placeholder.h"
#else
#include "l4_eng_task_placeholder.h"
#endif

#include "dk_top.h"  // the top, generated for the configuration (gen/kernel_<config>/)
