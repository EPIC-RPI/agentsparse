// Vitis top of d_had: interface pragmas and the stage call only (rule H4); the compute is
// in d_had.h. One call per kernel call (block control ap_ctrl_hs), every argument a FIFO
// stream (ap_fifo).
#include "d_had.h"
#include "dk_elem.h"

void d_had(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &mq,
           hls::stream<vec_t> &mh) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=mq
#pragma HLS INTERFACE mode=ap_fifo port=mh
  had_task(cmd, done, mq, mh);
}
