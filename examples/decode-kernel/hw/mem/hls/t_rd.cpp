// Vitis top of t_rd: interface pragmas and the call only (rule H4); the core is t_rd.h.
#include "dk_mem.h"

void t_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<baddr_t> &mem_ra,
          hls::stream<beat_t> &mem_rd, hls::stream<wbeat_t> &tab) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=mem_ra
#pragma HLS INTERFACE mode=ap_fifo port=mem_rd
#pragma HLS INTERFACE mode=ap_fifo port=tab
  t_rd_task(cmd, done, mem_ra, mem_rd, tab);
}
