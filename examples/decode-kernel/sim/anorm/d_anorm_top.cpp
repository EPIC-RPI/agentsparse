#include "d_anorm_top.h"

// the two engine streams as the indexable thing the core reads (index 1 unused at E = 1)
struct an_engines {
  hls::stream<aout_t> &a, &b;
  hls::stream<aout_t> &operator[](int k) { return k == 0 ? a : b; }
};

void d_anorm(hls::stream<cmd_t> &cmd, hls::stream<done_t> &done, hls::stream<aout_t> &aout0,
             hls::stream<aout_t> &aout1, hls::stream<fb_t> &asig, hls::stream<vec_t> &aq) {
#pragma HLS INTERFACE mode=ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=ap_fifo port=cmd
#pragma HLS INTERFACE mode=ap_fifo port=done
#pragma HLS INTERFACE mode=ap_fifo port=aout0
#pragma HLS INTERFACE mode=ap_fifo port=aout1
#pragma HLS INTERFACE mode=ap_fifo port=asig
#pragma HLS INTERFACE mode=ap_fifo port=aq
  an_engines aout = {aout0, aout1};
  anorm_task<AN_E, AN_KV>(cmd, done, aout, asig, aq);
}
