// Top-level prototype of d_qkv, shared by the Vitis top and the C testbench. One invocation
// per kernel call (kernel contract C13): commands until END, a done token a command.
#ifndef DK_QKV_H
#define DK_QKV_H
#include "dk_words.h"

typedef HLS_UINT(257) kw_t;  // a beat and last (S17, S22, S31, S40)
typedef HLS_UINT(32) w32_t;  // S18 ack, S28 sigma

void d_qkv(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<vec_t> &qkv_r,
           hls::stream<kw_t> &kvtab_rd, hls::stream<kw_t> kv_tok[N_KV],
           hls::stream<w32_t> kv_ack[N_KV], hls::stream<kw_t> frame[N_ENG],
           hls::stream<w32_t> &asig, hls::stream<kw_t> &pr_q);
#endif
