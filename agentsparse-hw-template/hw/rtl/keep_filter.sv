// Module:     keep_filter
// Function:   One registered stream stage: an element whose magnitude is at least the
//             threshold passes unchanged, any other is replaced by zero; out_keep flags
//             the survivors.
// Golden:     model/sparsify.py::keep_filter
// Golden-timing: model/sparsify.py::stage_timing
// Latency:    1 cycle from an accepted input to the output register; one element per
//             cycle when the output is not stalled
// Interfaces: threshold [static]: threshold (held while a stream runs);
//             in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data, out_keep (reset: out_valid,
//               out_data and out_keep all zero, RESET_OUTPUTS)
// Parameters: DATA_W, MAG_W, THRESH_W

`include "params.svh"

module keep_filter #(
    parameter int DATA_W   = `DATA_W,   // element bits
    parameter int MAG_W    = `MAG_W,    // magnitude bits (DATA_W + 1)
    parameter int THRESH_W = `THRESH_W  // threshold bits
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic        [THRESH_W-1:0] threshold,
    input  logic                       in_valid,
    output logic                       in_ready,
    input  logic signed [  DATA_W-1:0] in_data,
    output logic                       out_valid,
    input  logic                       out_ready,
    output logic signed [  DATA_W-1:0] out_data,
    output logic                       out_keep
);

  logic [MAG_W-1:0] mag;  // |in_data|
  logic             keep;  // in_data survives the threshold
  logic valid_d, valid_q;  // output register holds an element
  logic signed [DATA_W-1:0] data_d, data_q;
  logic keep_d, keep_q;

  abs_mag #(
      .DATA_W(DATA_W),
      .MAG_W (MAG_W)
  ) u_abs_mag (
      .value(in_data),
      .mag  (mag)
  );

  always_comb begin
    keep     = mag >= MAG_W'(threshold);
    // The output register can take an element when it is empty or being drained.
    in_ready = !valid_q || out_ready;
    valid_d  = valid_q;
    data_d   = data_q;
    keep_d   = keep_q;
    if (in_valid && in_ready) begin
      valid_d = 1'b1;
      data_d  = keep ? in_data : '0;
      keep_d  = keep;
    end else if (out_ready) begin
      valid_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_q <= 1'b0;
      data_q  <= '0;
      keep_q  <= 1'b0;
    end else begin
      valid_q <= valid_d;
      data_q  <= data_d;
      keep_q  <= keep_d;
    end
  end

  assign out_valid = valid_q;
  assign out_data  = data_q;
  assign out_keep  = keep_q;

endmodule
