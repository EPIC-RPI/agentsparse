// Top-level prototype shared by the Vitis wrapper and the C testbench.
#ifndef SPARSIFY_HLS_H
#define SPARSIFY_HLS_H
#include "sparsify_core.h"

void sparsify_hls(const data_t *x, data_t *y, count_t *count, count_t n, thresh_t threshold);
#endif
