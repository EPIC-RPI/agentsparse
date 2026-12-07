// Module:     sat_add
// Function:   One registered stream stage adding two signed elements; with SATURATE the
//             sum is clamped to the signed DATA_W-bit range, otherwise it wraps.
// Golden:     model/sat_add.py::sat_add
// Latency:    1 cycle from an accepted input to the output register; one element per
//             cycle when the output is not stalled
// Interfaces: in [stream]: in_valid, in_ready, in_a, in_b;
//             out [stream]: out_valid, out_ready, out_data (reset: out_valid and out_data
//               zero, RESET_OUTPUTS)
// Parameters: DATA_W, SATURATE, SUM_W

`include "params.svh"

module sat_add (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      in_valid,
    output logic                      in_ready,
    input  logic signed [`DATA_W-1:0] in_a,
    input  logic signed [`DATA_W-1:0] in_b,
    output logic                      out_valid,
    input  logic                      out_ready,
    output logic signed [`DATA_W-1:0] out_data
);

  // Ends of the signed DATA_W-bit range, written in SUM_W bits for the comparisons.
  localparam logic signed [`SUM_W-1:0] MaxVal = `SUM_W'((1 << (`DATA_W - 1)) - 1);
  localparam logic signed [`SUM_W-1:0] MinVal = -`SUM_W'(1 << (`DATA_W - 1));

  logic signed [ `SUM_W-1:0] sum;  // exact a + b, one bit wider than an operand
  logic signed [`DATA_W-1:0] result;  // the clamped or wrapped sum
  logic valid_d, valid_q;  // output register holds an element
  logic signed [`DATA_W-1:0] data_d, data_q;

  always_comb begin
    sum = `SUM_W'(in_a) + `SUM_W'(in_b);
    if (`SATURATE != 0 && sum > MaxVal) result = MaxVal[`DATA_W-1:0];
    else if (`SATURATE != 0 && sum < MinVal) result = MinVal[`DATA_W-1:0];
    else result = sum[`DATA_W-1:0];  // in range, or wrap-around when SATURATE = 0
    // The output register can take an element when it is empty or being drained.
    in_ready = !valid_q || out_ready;
    valid_d  = valid_q;
    data_d   = data_q;
    if (in_valid && in_ready) begin
      valid_d = 1'b1;
      data_d  = result;
    end else if (out_ready) begin
      valid_d = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_q <= 1'b0;
      data_q  <= '0;
    end else begin
      valid_q <= valid_d;
      data_q  <= data_d;
    end
  end

  assign out_valid = valid_q;
  assign out_data  = data_q;

endmodule
