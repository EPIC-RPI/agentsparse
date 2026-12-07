// Vitis top: interface pragmas and the stage call only (rule H4). The compute lives in
// sparsify_stages.h. A free-running unit (ap_ctrl_none): no start or done, one element per
// call, so the generated RTL is a stream stage like the rtl flavor's sparsify_unit. The
// two streams are AXI-stream (valid/ready, the house stream contract) with register
// slices on both sides; threshold and kept_count are plain wires (ap_none).
// hw/rtl/sparsify_hls.sv maps the generated port names to the house names.
#include "sparsify_stages.h"

void sparsify_hls(hls::stream<data_t> &in_s, hls::stream<word_t> &out_s, thresh_t threshold,
                  count_t *kept_count) {
#pragma HLS INTERFACE mode=ap_ctrl_none port=return
#pragma HLS INTERFACE mode=axis register_mode=both port=in_s
#pragma HLS INTERFACE mode=axis register_mode=both port=out_s
#pragma HLS INTERFACE mode=ap_none port=threshold
#pragma HLS INTERFACE mode=ap_none port=kept_count
  keep_filter(in_s, out_s, threshold, kept_count);
}
