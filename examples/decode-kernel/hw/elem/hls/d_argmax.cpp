// Vitis top of d_argmax: interface pragmas and the stage call only (rule H4); the compute
// is in d_argmax.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_argmax.h"
#include "dk_elem.h"

void d_argmax(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &y_logit,
              hls::stream<tok_t> &pr_tok) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=y_logit
#pragma HLS INTERFACE mode=ap_fifo port=pr_tok
  argmax_task(cmd, done, y_logit, pr_tok);
}
