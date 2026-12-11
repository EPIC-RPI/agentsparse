// Vitis top of w_rd: interface pragmas and the call only (rule H4); the core is w_rd.h.
#include "dk_mem.h"

void w_rd(hls::stream<cmd_t> &cmd, hls::stream<baddr_t> &mem_ra, hls::stream<beat_t> &mem_rd,
          hls::stream<wbeat_t> &wb) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=mem_ra
#pragma HLS INTERFACE mode=ap_fifo port=mem_rd
#pragma HLS INTERFACE mode=ap_fifo port=wb
  w_rd_task(cmd, mem_ra, mem_rd, wb);
}
