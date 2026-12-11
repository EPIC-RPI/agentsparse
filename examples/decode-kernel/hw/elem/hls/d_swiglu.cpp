// Vitis top of d_swiglu: interface pragmas and the stage call only (rule H4); the compute
// is in d_swiglu.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_swiglu.h"
#include "dk_elem.h"

void d_swiglu(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &y_gu,
              hls::stream<vec_t> &mq) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=y_gu
#pragma HLS INTERFACE mode=ap_fifo port=mq
  swiglu_task(cmd, done, y_gu, mq);
}
