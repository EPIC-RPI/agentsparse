// Vitis top of sb_rw, sbb's server: interface pragmas and the call only (rule H4); the core
// is sb_mux.h.
#include "dk_mem.h"

void sb_rw(hls::stream<sbqb_t> &xreq, hls::stream<sbw_t> &xrsp, hls::stream<baddr_t> &mem_ra,
           hls::stream<beat_t> &mem_rd, hls::stream<baddr_t> &mem_wa,
           hls::stream<beat_t> &mem_wd, hls::stream<wresp_t> &mem_wr) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=xreq
#pragma HLS INTERFACE mode=ap_fifo port=xrsp
#pragma HLS INTERFACE mode=ap_fifo port=mem_ra
#pragma HLS INTERFACE mode=ap_fifo port=mem_rd
#pragma HLS INTERFACE mode=ap_fifo port=mem_wa
#pragma HLS INTERFACE mode=ap_fifo port=mem_wd
#pragma HLS INTERFACE mode=ap_fifo port=mem_wr
  sb_srv_task<1, sbqb_t>(xreq, xrsp, mem_ra, mem_rd, mem_wa, mem_wd, mem_wr);
}
