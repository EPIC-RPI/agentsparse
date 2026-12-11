// Vitis top of e_rd: interface pragmas and the call only (rule H4); the core is e_rd.h.
#include "dk_mem.h"

void e_rd(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<wbeat_t> &row,
          hls::stream<tokw_t> &tokin, hls::stream<baddr_t> &emb_ra, hls::stream<beat_t> &emb_rd,
          hls::stream<baddr_t> &tok_ra, hls::stream<tokw_t> &tok_rd) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=row
#pragma HLS INTERFACE mode=ap_fifo port=tokin
#pragma HLS INTERFACE mode=ap_fifo port=emb_ra
#pragma HLS INTERFACE mode=ap_fifo port=emb_rd
#pragma HLS INTERFACE mode=ap_fifo port=tok_ra
#pragma HLS INTERFACE mode=ap_fifo port=tok_rd
  e_rd_task(cmd, done, row, tokin, emb_ra, emb_rd, tok_ra, tok_rd);
}
