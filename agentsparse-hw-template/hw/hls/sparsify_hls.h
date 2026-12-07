// Top-level prototype and port types shared by the Vitis top, the C testbench and the
// stage functions. Every width comes from params.h; HLS_INT / HLS_UINT are exact-width
// integers under Vitis and under plain g++ alike (the package's hls_compat.h).
#ifndef SPARSIFY_HLS_H
#define SPARSIFY_HLS_H
#include "hls_compat.h"
#include "params.h"

typedef HLS_INT(DATA_W) data_t;       // one element, signed DATA_W bits
typedef HLS_UINT(DATA_W + 1) word_t;  // one output transfer: bit DATA_W keep, below it the data
typedef HLS_UINT(THRESH_W) thresh_t;  // threshold, a non-negative magnitude
typedef HLS_UINT(COUNT_W) count_t;    // kept-element counter; it wraps

// One element per call (a free-running unit: no start, no done): read one element from
// in_s, write it (or zero) with its keep flag to out_s, and show the number of kept
// elements since reset, this one included, on kept_count. Zero every element with
// |x| < threshold (0 <= threshold < 2^THRESH_W).
void sparsify_hls(hls::stream<data_t> &in_s, hls::stream<word_t> &out_s, thresh_t threshold,
                  count_t *kept_count);
#endif
