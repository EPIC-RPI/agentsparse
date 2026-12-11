// Vitis top of d_hadq: d_quant with its site 3 replaced by d_had in fixed point fused with
// the quantiser (d_had and S38 leave the graph; mq is read directly). Interface pragmas and
// the stage call only (rule H4); the compute is in d_hadq.h, d_hadq_io.h and d_quant.h.
#include "d_hadq_io.h"
#include "dk_elem.h"

void d_hadq(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &nq,
            hls::stream<vec_t> &aq, hls::stream<vec_t> &mq, hls::stream<xq_t> &xq,
            hls::stream<xs_t> &xs, hls::stream<xq_t> &pr_tap) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=nq
#pragma HLS INTERFACE mode=ap_fifo port=aq
#pragma HLS INTERFACE mode=ap_fifo port=mq
#pragma HLS INTERFACE mode=ap_fifo port=xq
#pragma HLS INTERFACE mode=ap_fifo port=xs
#pragma HLS INTERFACE mode=ap_fifo port=pr_tap
  hadq_task(cmd, done, nq, aq, mq, xq, xs, pr_tap);
}
