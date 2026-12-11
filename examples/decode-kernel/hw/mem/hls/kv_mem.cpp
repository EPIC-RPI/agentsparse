// Vitis top of kv_mem: interface pragmas and the call only (rule H4); the core is kv_mem.h.
#include "dk_mem.h"

void kv_mem(hls::stream<mreq_t> &mreq, hls::stream<mrsp_t> &mrsp, hls::stream<kvaw_t> &aw,
            hls::stream<kvw_t> &w, hls::stream<kvb_t> &b, hls::stream<done_t> &mdone,
            hls::stream<baddr_t> &mem_ra, hls::stream<beat_t> &mem_rd,
            hls::stream<baddr_t> &mem_wa, hls::stream<beat_t> &mem_wd,
            hls::stream<wresp_t> &mem_wr, HLS_UINT(64) kv_bytes) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=mreq
#pragma HLS INTERFACE mode=ap_fifo port=mrsp
#pragma HLS INTERFACE mode=ap_fifo port=aw
#pragma HLS INTERFACE mode=ap_fifo port=w
#pragma HLS INTERFACE mode=ap_fifo port=b
#pragma HLS INTERFACE mode=ap_fifo port=mdone
#pragma HLS INTERFACE mode=ap_fifo port=mem_ra
#pragma HLS INTERFACE mode=ap_fifo port=mem_rd
#pragma HLS INTERFACE mode=ap_fifo port=mem_wa
#pragma HLS INTERFACE mode=ap_fifo port=mem_wd
#pragma HLS INTERFACE mode=ap_fifo port=mem_wr
#pragma HLS INTERFACE mode=ap_stable port=kv_bytes
  kv_mem_task(mreq, mrsp, aw, w, b, mdone, mem_ra, mem_rd, mem_wa, mem_wd, mem_wr, kv_bytes);
}
