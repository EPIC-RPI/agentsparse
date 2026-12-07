// Vitis top: interface pragmas and the stage call, nothing else.
#include "sparsify_hls.h"

static count_t twice(count_t v) { return v + v; }

void sparsify_hls(const data_t *x, data_t *y, count_t *count, count_t n, thresh_t threshold) {
#pragma HLS INTERFACE m_axi port = x offset = slave bundle = gmem0
#pragma HLS INTERFACE m_axi port = y offset = slave bundle = gmem1
#pragma HLS INTERFACE m_axi port = count offset = slave bundle = gmem0
#pragma HLS INTERFACE s_axilite port = n
#pragma HLS INTERFACE s_axilite port = threshold
#pragma HLS INTERFACE s_axilite port = return
  gate_stage(x, y, count, n, threshold);
}
