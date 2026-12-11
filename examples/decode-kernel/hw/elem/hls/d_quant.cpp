// Vitis top of d_quant: interface pragmas and the stage call only (rule H4); the compute
// is in d_quant.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_quant.h"
#include "dk_elem.h"

void d_quant(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &nq,
             hls::stream<vec_t> &aq, hls::stream<vec_t> &mh, hls::stream<xq_t> &xq,
             hls::stream<xs_t> &xs, hls::stream<xq_t> &pr_tap) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=nq
#pragma HLS INTERFACE mode=ap_fifo port=aq
#pragma HLS INTERFACE mode=ap_fifo port=mh
#pragma HLS INTERFACE mode=ap_fifo port=xq
#pragma HLS INTERFACE mode=ap_fifo port=xs
#pragma HLS INTERFACE mode=ap_fifo port=pr_tap
  quant_task(cmd, done, nq, aq, mh, xq, xs, pr_tap);
}
