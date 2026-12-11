// Vitis top of d_qkv: interface pragmas and the stage call only (rule H4); the compute is
// in d_qkv.h. One call per kernel call (block control ap_ctrl_hs), every argument a FIFO
// stream (ap_fifo), the per-head and per-engine streams as arrays.
#include "d_qkv.h"
#include "dk_qkv.h"

using dkq::qkv_task;  // the core is in namespace dkq (d_qkv.h)

void d_qkv(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &qkv_r,
           hls::stream<kw_t> &kvtab_rd, hls::stream<kw_t> kv_tok[N_KV],
           hls::stream<w32_t> kv_ack[N_KV], hls::stream<kw_t> frame[N_ENG],
           hls::stream<w32_t> &asig, hls::stream<kw_t> &pr_q) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=qkv_r
#pragma HLS INTERFACE mode=ap_fifo port=kvtab_rd
#pragma HLS INTERFACE mode=ap_fifo port=kv_tok
#pragma HLS INTERFACE mode=ap_fifo port=kv_ack
#pragma HLS INTERFACE mode=ap_fifo port=frame
#pragma HLS INTERFACE mode=ap_fifo port=asig
#pragma HLS INTERFACE mode=ap_fifo port=pr_q
  qkv_task(cmd, done, qkv_r, kvtab_rd, kv_tok, kv_ack, frame, asig, pr_q);
}
