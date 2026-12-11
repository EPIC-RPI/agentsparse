// Top-level prototypes of the element tasks, shared by the Vitis tops and the C testbench.
// Every task is one invocation per kernel call (kernel contract C13): it reads commands
// until END and answers each with a done token. Stream words: dk_words.h.
#ifndef DK_ELEM_H
#define DK_ELEM_H
#include "dk_words.h"

void d_norm(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &h,
            hls::stream<vec_t> &gain, hls::stream<vec_t> &nq);
void d_quant(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &nq,
             hls::stream<vec_t> &aq, hls::stream<vec_t> &mh, hls::stream<xq_t> &xq,
             hls::stream<xs_t> &xs, hls::stream<xq_t> &pr_tap);
void d_swiglu(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &y_gu,
              hls::stream<vec_t> &mq);
void d_rope(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &rope_tab,
            hls::stream<vec_t> &y_qkv, hls::stream<vec_t> &qkv_r);
void d_rscale(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<xs_t> &xs,
              hls::stream<acc_t> &acc, hls::stream<vec_t> &y_qkv, hls::stream<vec_t> &y_res,
              hls::stream<vec_t> &y_gu, hls::stream<vec_t> &y_logit);
void d_state(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &emb_h,
             hls::stream<vec_t> &y_res, hls::stream<vec_t> &h, hls::stream<vec_t> &pr_h);
void d_argmax(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &y_logit,
              hls::stream<tok_t> &pr_tok);
void d_had(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &mq,
           hls::stream<vec_t> &mh);
void d_hadq(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &nq,
            hls::stream<vec_t> &aq, hls::stream<vec_t> &mq, hls::stream<xq_t> &xq,
            hls::stream<xs_t> &xs, hls::stream<xq_t> &pr_tap);
void d_hadqf(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &mq,
             hls::stream<vec_t> &mh);
#endif
