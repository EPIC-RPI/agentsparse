// Vitis top of dk_seq: interface pragmas and the stage call only (rule H4); the logic is in
// dk_seq.h. One call per kernel call (block control ap_ctrl_hs); the scalars are the
// kernel's arguments 0 to 7, kv_cap and hq_f0..3 (contract 2.1); every stream an ap_fifo: the command bus (to
// cmd_demux), the done bus (from done_merge), the stat words (to st_wr), the clock's value
// (from K_seq_clk, read non-blocking) and its stop word (to K_seq_clk).
#include "dk_seq.h"

void dk_seq(u32 n_steps, u32 pos0, u32 tok0, u32 mode, u32 probe, u32 eos, u32 attn_frames,
            u32 attn_dense, u32 kv_cap, u32 hq_f0, u32 hq_f1, u32 hq_f2, u32 hq_f3,
            hls::stream<bus_t> &cmd, hls::stream<bus_t> &done,
            hls::stream<stat_t> &stat, hls::stream<u64> &clk_now,
            hls::stream<clk_stop_t> &clk_stop) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_none port=n_steps
#pragma HLS INTERFACE mode=ap_none port=pos0
#pragma HLS INTERFACE mode=ap_none port=tok0
#pragma HLS INTERFACE mode=ap_none port=mode
#pragma HLS INTERFACE mode=ap_none port=probe
#pragma HLS INTERFACE mode=ap_none port=eos
#pragma HLS INTERFACE mode=ap_none port=attn_frames
#pragma HLS INTERFACE mode=ap_none port=attn_dense
#pragma HLS INTERFACE mode=ap_none port=kv_cap
#pragma HLS INTERFACE mode=ap_none port=hq_f0
#pragma HLS INTERFACE mode=ap_none port=hq_f1
#pragma HLS INTERFACE mode=ap_none port=hq_f2
#pragma HLS INTERFACE mode=ap_none port=hq_f3
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=stat
#pragma HLS INTERFACE mode=ap_fifo port=clk_now
#pragma HLS INTERFACE mode=ap_fifo port=clk_stop
  seq_task(n_steps, pos0, tok0, mode, probe, eos, attn_frames, attn_dense, kv_cap, hq_f0, hq_f1,
           hq_f2, hq_f3, cmd, done, stat, clk_now, clk_stop);
}
