// A one-task TAPA graph of d_qkv for `tapa compile` (tapa/compile.sh): the task exactly as
// the kernel's graph instantiates it, its stream arrays inside the graph (a top's ports
// cannot be istreams / ostreams: HLS 207-814), one forwarder task per array to the top's
// single streams. At the point's N_KV = N_ENG = 2 (toy-D, the default point) only.
// (dk-seq a framework limitation noted by the study: a task that passes software simulation can fail tapa compile.)
#include "dk_qkv_task.h"

#if N_KV != 2 || N_ENG != 2
#error "qkv_top.cpp is written for N_KV = N_ENG = 2"
#endif

void QkvFwdOut(tapa::istreams<dkq::kw_t, 2> &in, tapa::ostream<dkq::kw_t> &o0,
               tapa::ostream<dkq::kw_t> &o1) {
  for (;;) {
#pragma HLS pipeline off  // a pipelined forwarder holds a word until the next one (asp lint --hls-build HS1)
    if (!in[0].empty()) o0.write(in[0].read());
    if (!in[1].empty()) o1.write(in[1].read());
  }
}

void QkvFwdAck(tapa::istream<dkq::w32_t> &i0, tapa::istream<dkq::w32_t> &i1,
               tapa::ostreams<dkq::w32_t, 2> &out) {
  for (;;) {
#pragma HLS pipeline off  // a pipelined forwarder holds a word until the next one (asp lint --hls-build HS1)
    if (!i0.empty()) out[0].write(i0.read());
    if (!i1.empty()) out[1].write(i1.read());
  }
}

void QkvTop(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &qkv_r,
            tapa::istream<dkq::kw_t> &kvtab_rd, tapa::ostream<dkq::kw_t> &kv_tok0,
            tapa::ostream<dkq::kw_t> &kv_tok1, tapa::istream<dkq::w32_t> &kv_ack0,
            tapa::istream<dkq::w32_t> &kv_ack1, tapa::ostream<dkq::kw_t> &frame0,
            tapa::ostream<dkq::kw_t> &frame1, tapa::ostream<dkq::w32_t> &asig,
            tapa::ostream<dkq::kw_t> &pr_q) {
  tapa::streams<dkq::kw_t, N_KV> tok("tok");
  tapa::streams<dkq::w32_t, N_KV> ack("ack");
  tapa::streams<dkq::kw_t, N_ENG> frm("frm");
  tapa::task()
      .invoke(d_qkv, cmd, done, qkv_r, kvtab_rd, tok, ack, frm, asig, pr_q)
      .invoke<tapa::detach>(QkvFwdOut, tok, kv_tok0, kv_tok1)
      .invoke<tapa::detach>(QkvFwdAck, kv_ack0, kv_ack1, ack)
      .invoke<tapa::detach>(QkvFwdOut, frm, frame0, frame1);
}
