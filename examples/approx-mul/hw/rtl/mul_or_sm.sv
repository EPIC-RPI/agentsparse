// Module:     mul_or_sm
// Function:   Signed lower-OR approximate multiplier in sign-magnitude form: |a| * |b| on an
//             unsigned array whose columns >= K are summed exactly and whose columns < K are
//             each the OR of their bits, plus C when both operands are non-zero; the result
//             is negated when the operand signs differ.
// Golden:     model/approx_mul.py::mul_or_sm
// Latency:    combinational
// Interfaces: a, b (two's complement operands, no handshake); y (product, no handshake)
// Parameters: W, K, C_SM (module parameter C; OUT_W = 2*W derived)
//
// A W-bit magnitude holds |-2^(W-1)| = 2^(W-1), so the most negative operand needs no extra
// bit. The magnitude product is at most 2^(2W-2) + C, inside OUT_W bits after negation.

`include "params.svh"

module mul_or_sm #(
    parameter  int W     = `W,     // operand bits
    parameter  int K     = `K,     // low columns reduced by OR (0: exact multiplier)
    parameter  int C     = `C_SM,  // correction constant, added when a != 0 and b != 0
    localparam int OUT_W = 2 * W   // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  // Columns 0..K-1: the OR-reduced part of the array.
  localparam logic [OUT_W-1:0] LOW_MASK = OUT_W'((1 << K) - 1);

  logic [W-1:0] mag_a;  // |a|
  logic [W-1:0] mag_b;  // |b|
  logic [OUT_W-1:0] row[W];  // rows of the unsigned array, shifted to their columns
  logic [OUT_W-1:0] high_sum;  // exact sum of every row bit in columns >= K
  logic [OUT_W-1:0] low_or;  // per column < K: OR of the row bits in that column
  logic [OUT_W-1:0] mag;  // approximate |a| * |b|
  logic nonzero;  // both operands non-zero: the correction applies

  assign mag_a = a[W-1] ? W'(-a) : a;
  assign mag_b = b[W-1] ? W'(-b) : b;

  for (genvar j = 0; j < W; j++) begin : g_row
    assign row[j] = OUT_W'(mag_a & {W{mag_b[j]}}) << j;
  end

  always_comb begin
    high_sum = '0;
    low_or   = '0;
    for (int j = 0; j < W; j++) begin
      high_sum = high_sum + (row[j] & ~LOW_MASK);  // columns >= K: adders
      low_or   = low_or | (row[j] & LOW_MASK);  // columns < K: one OR per column
    end
    nonzero = (|a) & (|b);
    // high_sum is zero in columns < K, so adding low_or there produces no carry; only the
    // correction constant can carry into column K.
    mag = high_sum + low_or + (nonzero ? OUT_W'(C) : '0);
    y = (a[W-1] ^ b[W-1]) ? -mag : mag;
  end

endmodule : mul_or_sm
