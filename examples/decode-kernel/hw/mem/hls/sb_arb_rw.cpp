// Vitis top of sb_arb_rw, sbb's arbiter: interface pragmas and the call only (rule H4); the
// core is sb_mux.h.
#include "dk_mem.h"

void sb_arb_rw(hls::stream<sbw_t> req[SB_CLIENTS], hls::stream<sbw_t> rsp[SB_CLIENTS],
               hls::stream<sbqb_t> &xreq, hls::stream<sbw_t> &xrsp) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=req
#pragma HLS INTERFACE mode=ap_fifo port=rsp
#pragma HLS INTERFACE mode=ap_fifo port=xreq
#pragma HLS INTERFACE mode=ap_fifo port=xrsp
  sb_arb_task<1, sbqb_t>(req, rsp, xreq, xrsp);
}
