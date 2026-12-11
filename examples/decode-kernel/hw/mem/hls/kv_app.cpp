// Vitis top of kv_app: interface pragmas and the call only (rule H4); the core is kv_app.h.
#include "dk_mem.h"

void kv_app(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<wbeat_t> &tok,
            hls::stream<kvack_t> &ack, hls::stream<kvaw_t> &aw, hls::stream<kvw_t> &w,
            hls::stream<kvb_t> &b, HLS_UINT(64) kv_bytes) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=tok
#pragma HLS INTERFACE mode=ap_fifo port=ack
#pragma HLS INTERFACE mode=ap_fifo port=aw
#pragma HLS INTERFACE mode=ap_fifo port=w
#pragma HLS INTERFACE mode=ap_fifo port=b
#pragma HLS INTERFACE mode=ap_stable port=kv_bytes
  kv_app_task(cmd, done, tok, ack, aw, w, b, kv_bytes);
}
