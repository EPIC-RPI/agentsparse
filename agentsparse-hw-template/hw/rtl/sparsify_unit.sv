// Module:     sparsify_unit
// Function:   Streaming threshold sparsifier: keep_filter on the data path and a
//             kept_counter watching its output stream. Wiring only.
// Golden:     model/sparsify.py::sparsify_stream
// Golden-timing: model/sparsify.py::stage_timing
// Latency:    1 cycle (keep_filter); kept_count includes an output transfer one cycle
//             after it happens
// Interfaces: threshold [static]: threshold (held while a stream runs);
//             in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data, out_keep (reset: as in
//               the filter stage);
//             kept count [level]: kept_count (since reset; zero after reset)
// Parameters: DATA_W, MAG_W, THRESH_W, COUNT_W

`include "params.svh"

module sparsify_unit (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic        [`THRESH_W-1:0] threshold,
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic signed [  `DATA_W-1:0] in_data,
    output logic                        out_valid,
    input  logic                        out_ready,
    output logic signed [  `DATA_W-1:0] out_data,
    output logic                        out_keep,
    output logic        [ `COUNT_W-1:0] kept_count
);

  // The top passes the generated values (params.svh) down to its leaves.
  keep_filter #(
      .DATA_W  (`DATA_W),
      .MAG_W   (`MAG_W),
      .THRESH_W(`THRESH_W)
  ) u_keep_filter (
      .clk      (clk),
      .rst_n    (rst_n),
      .threshold(threshold),
      .in_valid (in_valid),
      .in_ready (in_ready),
      .in_data  (in_data),
      .out_valid(out_valid),
      .out_ready(out_ready),
      .out_data (out_data),
      .out_keep (out_keep)
  );

  kept_counter #(
      .COUNT_W(`COUNT_W)
  ) u_kept_counter (
      .clk     (clk),
      .rst_n   (rst_n),
      .in_valid(out_valid),
      .in_ready(out_ready),
      .in_keep (out_keep),
      .count   (kept_count)
  );

endmodule
