// Vitis top of d_hadqf (d_had in fixed point, d_had's float S38 output: a drop-in with no
// stream change): interface pragmas and the stage call only (rule H4).
#include "d_hadq_io.h"
#include "dk_elem.h"

void d_hadqf(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &mq,
             hls::stream<vec_t> &mh) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=mq
#pragma HLS INTERFACE mode=ap_fifo port=mh
  hadqf_task(cmd, done, mq, mh);
}
