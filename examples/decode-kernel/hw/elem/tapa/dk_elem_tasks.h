// The element tasks as TAPA tasks: each a one-line body that calls its portable core
// (hw/hls/<task>.h, the same template the Vitis top hw/hls/<task>.cpp instantiates on
// hls::stream) on TAPA's istream / ostream. Word layouts: kernel contract 3.2;
// hw/hls/dk_words.h. Signatures: tapa/README.md. What sets a task's rate and structure
// (pipelines at II = 1, banked stores, the multiplier's DSP latency, d_had's dataflow
// region and dependence distances) is in the cores as the DK_ macros of dk_words.h, which
// are pragmas under a TAPA compile as under the Vitis tops; hw/hls/directives.tcl holds
// only this study's flow configuration and trip counts, and is not needed here.
#ifndef DK_ELEM_TASKS_H
#define DK_ELEM_TASKS_H
#include <cstdint>

#include <ap_int.h>
#include <hls_stream.h>
#include <tapa.h>

#define HLS_INT(W) ap_int<W>
#define HLS_UINT(W) ap_uint<W>
#define HLS_UNROLL() _Pragma("HLS unroll")
#include "d_argmax.h"
#include "d_had.h"
#include "d_norm.h"
#include "d_quant.h"
#include "d_rope.h"
#include "d_rscale.h"
#include "d_state.h"
#include "d_swiglu.h"

// d_state (unit 2): emb_h S3 in, y_res S13 in; h S4 out, pr_h S29 out.
void d_state(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
             tapa::istream<vec_t> &emb_h, tapa::istream<vec_t> &y_res,
             tapa::ostream<vec_t> &h, tapa::ostream<vec_t> &pr_h) {
  state_task(cmd, done, emb_h, y_res, h, pr_h);
}

// d_norm (unit 3): h S4 and the gain row S36 in; nq S5 out.
void d_norm(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &h,
            tapa::istream<vec_t> &gain, tapa::ostream<vec_t> &nq) {
  norm_task(cmd, done, h, gain, nq);
}

// d_quant (unit 4): nq S5, aq S6, mh S38 in; xq S8, xs S9, pr_tap S30 out.
void d_quant(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &nq,
             tapa::istream<vec_t> &aq, tapa::istream<vec_t> &mh, tapa::ostream<xq_t> &xq,
             tapa::ostream<xs_t> &xs, tapa::ostream<xq_t> &pr_tap) {
  quant_task(cmd, done, nq, aq, mh, xq, xs, pr_tap);
}

// d_rscale (unit 7): xs S9, acc S11 in; y_qkv S12, y_res S13, y_gu S14, y_logit S15 out.
void d_rscale(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<xs_t> &xs,
              tapa::istream<acc_t> &acc, tapa::ostream<vec_t> &y_qkv,
              tapa::ostream<vec_t> &y_res, tapa::ostream<vec_t> &y_gu,
              tapa::ostream<vec_t> &y_logit) {
  rscale_task(cmd, done, xs, acc, y_qkv, y_res, y_gu, y_logit);
}

// d_rope (unit 8): the rotary row S37 and y_qkv S12 in; qkv_r S16 out.
void d_rope(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
            tapa::istream<vec_t> &rope_tab, tapa::istream<vec_t> &y_qkv,
            tapa::ostream<vec_t> &qkv_r) {
  rope_task(cmd, done, rope_tab, y_qkv, qkv_r);
}

// d_swiglu (unit 15): y_gu S14 in; mq S7 out.
void d_swiglu(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
              tapa::istream<vec_t> &y_gu, tapa::ostream<vec_t> &mq) {
  swiglu_task(cmd, done, y_gu, mq);
}

// d_argmax (unit 16): y_logit S15 in; pr_tok S32 out.
void d_argmax(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done,
              tapa::istream<vec_t> &y_logit, tapa::ostream<tok_t> &pr_tok) {
  argmax_task(cmd, done, y_logit, pr_tok);
}

// d_had (unit 20): mq S7 in; mh S38 out.
void d_had(tapa::istream<cmd_t> &cmd, tapa::ostream<done_t> &done, tapa::istream<vec_t> &mq,
           tapa::ostream<vec_t> &mh) {
  had_task(cmd, done, mq, mh);
}
#endif
