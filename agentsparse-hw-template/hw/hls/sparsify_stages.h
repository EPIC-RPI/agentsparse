// Stage functions of the hls worked example: the portable core. Plain C++ plus the
// package's hls_compat.h: no vendor header, no interface pragma, no tuning directive
// (rules H1-H3). Tuning lives in directives.tcl, keyed by function and loop names.
#ifndef SPARSIFY_STAGES_H
#define SPARSIFY_STAGES_H
#include "hls_compat.h"
#include "sparsify_hls.h"

typedef HLS_UINT(MAG_W) mag_t;          // |element|, one bit wider than an element
typedef HLS_INT(DATA_W + 1) wide_t;     // an element with room for its negation
typedef HLS_UINT(DATA_W) data_bits_t;   // an element's bits, unsigned

// Stage:      magnitude
// Function:   Magnitude of one signed element, MAG_W = DATA_W + 1 bits wide so the
//             magnitude of the most negative value fits.
// Golden:     model/sparsify.py::magnitude
// Latency:    combinational (inlined into keep_filter)
// Interfaces: value [level]: v (no handshake);
//             magnitude [level]: return
// Parameters: DATA_W, MAG_W
static inline mag_t magnitude(data_t v) {
  const wide_t wide = v;
  return (mag_t)(wide < 0 ? (wide_t)(-wide) : wide);
}

// Stage:      keep_filter
// Function:   One element per call: passes it when its magnitude is at least the
//             threshold, else zero, with the keep flag in bit DATA_W of the output word,
//             and counts the kept elements since reset into kept_count.
// Golden:     model/sparsify.py::sparsify_stream
// Latency:    the pipeline depth csynth reports (directives.tcl pipelines the top at
//             II=1), plus the AXI-stream register slices of the two streams
// Interfaces: in [stream]: in_s (one element per call);
//             out [stream]: out_s (one word per call);
//             threshold [static]: threshold;
//             kept count [level]: kept_count (written every call)
// Parameters: DATA_W, MAG_W, THRESH_W, COUNT_W
static void keep_filter(hls::stream<data_t> &in_s, hls::stream<word_t> &out_s,
                        thresh_t threshold, count_t *kept_count) {
  static count_t kept = 0;  // reset by directives.tcl (set hls_reset all)
  const data_t v = in_s.read();
  const bool k = magnitude(v) >= threshold;
  const data_bits_t bits = k ? (data_bits_t)v : (data_bits_t)0;
  out_s.write(((word_t)k << DATA_W) | (word_t)bits);
  kept += k ? 1 : 0;
  *kept_count = kept;
}
#endif
