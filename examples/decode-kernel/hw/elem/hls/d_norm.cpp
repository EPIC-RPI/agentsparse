// Vitis top of d_norm: interface pragmas and the stage call only (rule H4); the compute
// is in d_norm.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo: X_dout / X_empty_n / X_read in, X_din / X_full_n / X_write out).
#include "d_norm.h"
#include "dk_elem.h"

void d_norm(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &h,
            hls::stream<vec_t> &gain, hls::stream<vec_t> &nq) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=h
#pragma HLS INTERFACE mode=ap_fifo port=gain
#pragma HLS INTERFACE mode=ap_fifo port=nq
  norm_task(cmd, done, h, gain, nq);
}
