// Vitis top of d_state: interface pragmas and the stage call only (rule H4); the compute
// is in d_state.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_state.h"
#include "dk_elem.h"

void d_state(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &emb_h,
             hls::stream<vec_t> &y_res, hls::stream<vec_t> &h, hls::stream<vec_t> &pr_h) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=emb_h
#pragma HLS INTERFACE mode=ap_fifo port=y_res
#pragma HLS INTERFACE mode=ap_fifo port=h
#pragma HLS INTERFACE mode=ap_fifo port=pr_h
  state_task(cmd, done, emb_h, y_res, h, pr_h);
}
