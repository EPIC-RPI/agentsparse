// Vitis top of sb_rd, sba's server: interface pragmas and the call only (rule H4); the core
// is sb_mux.h. The master is read only: its write channels are local streams no request
// reaches (a write to sba is refused, status 9, with no memory access).
#include "dk_mem.h"

void sb_rd(hls::stream<sbqa_t> &xreq, hls::stream<sbw_t> &xrsp, hls::stream<baddr_t> &mem_ra,
           hls::stream<beat_t> &mem_rd) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=xreq
#pragma HLS INTERFACE mode=ap_fifo port=xrsp
#pragma HLS INTERFACE mode=ap_fifo port=mem_ra
#pragma HLS INTERFACE mode=ap_fifo port=mem_rd
  static hls::stream<baddr_t> wa;
  static hls::stream<beat_t> wd;
  static hls::stream<wresp_t> wb;
  sb_srv_task<0, sbqa_t>(xreq, xrsp, mem_ra, mem_rd, wa, wd, wb);
}
