// Vitis top of attn_rmux: interface pragmas and the call only (rule H4); the core is
// attn_rmux.h.
#include "dk_mem.h"

void attn_rmux(hls::stream<mreq_t> &areq, hls::stream<mrsp_t> &arsp,
               hls::stream<mreq_t> mreq[RMUX_PORTS], hls::stream<mrsp_t> mrsp[RMUX_PORTS],
               hls::stream<done_t> &rdone, HLS_UINT(32) eng, HLS_UINT(32) kv_bytes) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=areq
#pragma HLS INTERFACE mode=ap_fifo port=arsp
#pragma HLS INTERFACE mode=ap_fifo port=mreq
#pragma HLS INTERFACE mode=ap_fifo port=mrsp
#pragma HLS INTERFACE mode=ap_fifo port=rdone
#pragma HLS INTERFACE mode=ap_stable port=eng
#pragma HLS INTERFACE mode=ap_stable port=kv_bytes
  rmux_task(areq, arsp, mreq, mrsp, rdone, eng, kv_bytes);
}
