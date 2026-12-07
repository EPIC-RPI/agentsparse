// Module:     sparsify_top
// Function:   Streams elements through magnitude_gate and counts the survivors with
//             kept_counter.
// Golden:     none (structural)
// Latency:    combinational on the data path (an element leaves in the cycle it
//             arrives); kept_count includes a transfer 1 cycle after it
// Interfaces: in_valid/in_ready/in_data (input stream); out_valid/out_ready/out_data
//             with out_keep (output stream); threshold (static); clear (synchronous
//             restart of the count); kept_count (output)
// Parameters: DATA_W, COUNT_W

`include "params.svh"

module sparsify_top (
    input logic clk,
    input logic rst_n,
    input logic clear,

    input  logic                      in_valid,
    output logic                      in_ready,
    input  logic signed [`DATA_W-1:0] in_data,

    output logic                      out_valid,
    input  logic                      out_ready,
    output logic signed [`DATA_W-1:0] out_data,
    output logic                      out_keep,

    input  logic [ `DATA_W-2:0] threshold,
    output logic [`COUNT_W-1:0] kept_count
);

  assign out_valid = in_valid;
  assign in_ready  = out_ready;

  magnitude_gate u_gate (
      .in_data  (in_data),
      .threshold(threshold),
      .out_data (out_data),
      .keep     (out_keep)
  );

  kept_counter u_count (
      .clk     (clk),
      .rst_n   (rst_n),
      .clear   (clear),
      .in_valid(out_valid),
      .in_ready(out_ready),
      .in_keep (out_keep),
      .count   (kept_count)
  );

endmodule
