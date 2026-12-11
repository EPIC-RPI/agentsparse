// Vitis top of p_wr: interface pragmas and the call only (rule H4); the core is p_wr.h.
#include "dk_mem.h"

void p_wr(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<pvec_t> &pr_h,
          hls::stream<ptap_t> &pr_tap, hls::stream<ptap_t> &pr_q, hls::stream<ptok_t> &pr_tok,
          hls::stream<ptin_t> &pr_tokin, hls::stream<baddr_t> &dump_wa,
          hls::stream<beat_t> &dump_wd, hls::stream<wresp_t> &dump_wr, HLS_UINT(32) probe) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=pr_h
#pragma HLS INTERFACE mode=ap_fifo port=pr_tap
#pragma HLS INTERFACE mode=ap_fifo port=pr_q
#pragma HLS INTERFACE mode=ap_fifo port=pr_tok
#pragma HLS INTERFACE mode=ap_fifo port=pr_tokin
#pragma HLS INTERFACE mode=ap_fifo port=dump_wa
#pragma HLS INTERFACE mode=ap_fifo port=dump_wd
#pragma HLS INTERFACE mode=ap_fifo port=dump_wr
#pragma HLS INTERFACE mode=ap_stable port=probe
  p_wr_task(cmd, done, pr_h, pr_tap, pr_q, pr_tok, pr_tokin, dump_wa, dump_wd, dump_wr, probe);
}
