// Vitis top of d_rope: interface pragmas and the stage call only (rule H4); the compute
// is in d_rope.h. One call per kernel call (block control ap_ctrl_hs), every argument a
// FIFO stream (ap_fifo).
#include "d_rope.h"
#include "dk_elem.h"

void d_rope(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &rope_tab,
            hls::stream<vec_t> &y_qkv, hls::stream<vec_t> &qkv_r) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=rope_tab
#pragma HLS INTERFACE mode=ap_fifo port=y_qkv
#pragma HLS INTERFACE mode=ap_fifo port=qkv_r
  rope_task(cmd, done, rope_tab, y_qkv, qkv_r);
}
