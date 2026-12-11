// Module:     l4_gscale
// Function:   Group scale: each of a beat's two group sums times its 16-bit mantissa,
//             the two products added, the sum shifted left HI_SHIFT in the head's high
//             pass; two registered stages, the side bits travelling with the beat.
// Golden:     model/l4.py::gscale
// Latency:    2 cycles from in_valid to out_valid; one beat per cycle, no back-pressure
// Interfaces: in [valid-only]: in_valid, in_g0, in_g1, in_m0, in_m1, in_shift, in_side;
//             out [valid-only]: out_valid, out_val, out_side
// Parameters: GSUM_W, M_W, SCL_W, HI_SHIFT, GS_SIDE_W

`include "params.svh"

module l4_gscale #(
    parameter int unsigned GSUM_W   = `GSUM_W,    // group sum bits (signed)
    parameter int unsigned M_W      = `M_W,       // mantissa bits (unsigned)
    parameter int unsigned SCL_W    = `SCL_W,     // scaled pair bits (signed)
    parameter int unsigned HI_SHIFT = `HI_SHIFT,  // the high nibble's weight, log2
    parameter int unsigned SIDE_W   = `GS_SIDE_W  // side bits carried along
) (
    input logic clk,
    input logic rst_n,

    input logic                     in_valid,
    input logic signed [GSUM_W-1:0] in_g0,
    input logic signed [GSUM_W-1:0] in_g1,
    input logic        [   M_W-1:0] in_m0,
    input logic        [   M_W-1:0] in_m1,
    input logic                     in_shift,
    input logic        [SIDE_W-1:0] in_side,

    output logic                     out_valid,
    output logic signed [ SCL_W-1:0] out_val,
    output logic        [SIDE_W-1:0] out_side
);

  localparam int unsigned PM_W = GSUM_W + M_W + 1;  // a group's scaled sum
  localparam int unsigned PS_W = PM_W + 1;  // the pair's sum

  logic signed [M_W:0] m0_s, m1_s;  // the mantissas as non-negative signed values
  logic signed [PM_W-1:0] p0, p1, p0_q, p1_q;  // scaled group sums
  logic signed [PS_W-1:0] pair;  // their sum
  logic signed [SCL_W-1:0] val, val_q;  // the sum, shifted in the high pass
  logic v1_q, v2_q, shift_q;
  logic [SIDE_W-1:0] side1_q, side2_q;

  assign m0_s = $signed({1'b0, in_m0});
  assign m1_s = $signed({1'b0, in_m1});
  assign p0   = PM_W'(in_g0) * PM_W'(m0_s);
  assign p1   = PM_W'(in_g1) * PM_W'(m1_s);
  assign pair = PS_W'(p0_q) + PS_W'(p1_q);
  assign val  = shift_q ? (SCL_W'(pair) <<< HI_SHIFT) : SCL_W'(pair);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      v1_q <= 1'b0;
      v2_q <= 1'b0;
    end else begin
      v1_q <= in_valid;
      v2_q <= v1_q;
    end
  end

  always_ff @(posedge clk) begin
    if (in_valid) begin
      p0_q    <= p0;
      p1_q    <= p1;
      shift_q <= in_shift;
      side1_q <= in_side;
    end
    if (v1_q) begin
      val_q   <= val;
      side2_q <= side1_q;
    end
  end

  assign out_valid = v2_q;
  assign out_val   = val_q;
  assign out_side  = side2_q;

endmodule : l4_gscale
