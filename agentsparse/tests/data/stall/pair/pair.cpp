// A small Vitis HLS dataflow task for the `asp harness stall` regression
// (tests/test_stall_hls.py), written for these tests. Two input streams a and b feed a
// consumer through two internal FIFOs: `feed` forwards a group of G words of a into fa,
// then G words of b into fb; `combine` pops one word of fa and one of fb for every output
// word, out[i] = 3 * a[i] + b[i].
//
// The deadlock class: combine needs fb's first word of a group after one word of fa, but
// feed writes fb only after it has written all G words of fa. With fa two deep (FA_DEPTH
// 2), fa fills, feed blocks on it while it still owes fb, and combine waits on fb: the RTL
// deadlocks. C simulation runs feed to the end before combine (dataflow processes are
// sequential calls there, streams unbounded) and passes. FA_DEPTH 8 (>= G) is the fix.
#include <cstdint>

#include <hls_stream.h>

#ifndef FA_DEPTH
#define FA_DEPTH 2
#endif

constexpr int G = 8;  // words of a forwarded before the first word of b, per group

static void feed(hls::stream<uint32_t>& a, hls::stream<uint32_t>& b,
                 hls::stream<uint32_t>& fa, hls::stream<uint32_t>& fb, uint32_t groups) {
  for (uint32_t g = 0; g < groups; ++g) {
    for (int i = 0; i < G; ++i) {
#pragma HLS pipeline II = 1
      fa.write(a.read());
    }
    for (int i = 0; i < G; ++i) {
#pragma HLS pipeline II = 1
      fb.write(b.read());
    }
  }
}

static void combine(hls::stream<uint32_t>& fa, hls::stream<uint32_t>& fb,
                    hls::stream<uint32_t>& out, uint32_t groups) {
  for (uint32_t i = 0; i < groups * G; ++i) {
#pragma HLS pipeline II = 1
    uint32_t x = fa.read();
    uint32_t y = fb.read();
    out.write(3 * x + y);
  }
}

void pair_top(hls::stream<uint32_t>& a, hls::stream<uint32_t>& b,
              hls::stream<uint32_t>& out, uint32_t groups) {
#pragma HLS interface mode = ap_fifo port = a
#pragma HLS interface mode = ap_fifo port = b
#pragma HLS interface mode = ap_fifo port = out
#pragma HLS dataflow
  hls::stream<uint32_t> fa("fa");
  hls::stream<uint32_t> fb("fb");
#if FA_DEPTH == 8
#pragma HLS stream variable = fa depth = 8
#else
#pragma HLS stream variable = fa depth = 2
#endif
#pragma HLS stream variable = fb depth = 2
  feed(a, b, fa, fb, groups);
  combine(fa, fb, out, groups);
}
