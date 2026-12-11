// Vitis top of d_rscale: interface pragmas and the stage call only (rule H4); the compute
// is in d_rscale.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_rscale.h"
#include "dk_elem.h"

void d_rscale(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<xs_t> &xs,
              hls::stream<acc_t> &acc, hls::stream<vec_t> &y_qkv, hls::stream<vec_t> &y_res,
              hls::stream<vec_t> &y_gu, hls::stream<vec_t> &y_logit) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=xs
#pragma HLS INTERFACE mode=ap_fifo port=acc
#pragma HLS INTERFACE mode=ap_fifo port=y_qkv
#pragma HLS INTERFACE mode=ap_fifo port=y_res
#pragma HLS INTERFACE mode=ap_fifo port=y_gu
#pragma HLS INTERFACE mode=ap_fifo port=y_logit
  rscale_task(cmd, done, xs, acc, y_qkv, y_res, y_gu, y_logit);
}
