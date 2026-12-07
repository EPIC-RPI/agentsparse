// Portable core of the sparsify study: one function per pipeline stage, plain C++ through
// the compatibility header. No vendor header, no interface pragma, no tuning directive:
// interfaces live in the top (sparsify_hls.cpp), tuning in directives.tcl by loop label.
#ifndef SPARSIFY_CORE_H
#define SPARSIFY_CORE_H
#include "hls_compat.h"
#include <hls_stream.h>
#include "params.h"

typedef HLS_INT(DATA_W) data_t;        // one element, signed DATA_W bits
typedef HLS_INT(DATA_W + 1) wide_t;    // an element sign-extended by one bit
typedef HLS_UINT(DATA_W + 1) mag_t;    // |element|, exact for every DATA_W-bit value
typedef HLS_UINT(DATA_W - 1) thresh_t; // a non-negative magnitude
typedef HLS_UINT(COUNT_W) count_t;     // element counts and indices

// Stage:      gate_stage
// Function:   Zeroes every element of x[0..n) whose magnitude is below the threshold into
//             y and counts the survivors.
// Golden:     model/sparsify.py::gate_vector
// Latency:    n cycles plus the loop's pipeline depth (gate_loop: II=1)
// Interfaces: x (n elements in); y (n elements out); count (one value out); n,
//             threshold (scalars, static for the call)
// Parameters: DATA_W, COUNT_W
static void gate_stage(const data_t *x, data_t *y, count_t *count, count_t n,
                       thresh_t threshold) {
  count_t kept = 0;
gate_loop:
  for (count_t i = 0; i < n; i++) {
#pragma HLS pipeline II = 1
    const wide_t v = x[i];
    const mag_t mag = (mag_t)(v < 0 ? (wide_t)(-v) : v);
    const bool keep = mag >= (mag_t)threshold;
    y[i] = keep ? x[i] : (data_t)0;
    kept += keep ? 1 : 0;
  }
  count[0] = kept;
}
#endif
