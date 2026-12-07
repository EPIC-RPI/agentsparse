// Module:     mul_or_sm_kc
// Function:   Signed lower-OR approximate multiplier in sign-magnitude form: |a| * |b| on an
//             unsigned array whose columns >= K are summed exactly and whose columns < K are
//             each the OR of their bits, plus C when both operands are non-zero; the result
//             is negated when the operand signs differ.
// Golden:     cells/param/or_kc.py::mul_or_sm_kc (model/approx_mul.py::mul_or_sm)
// Latency:    combinational
// Interfaces: a, b (two's complement operands, no handshake); y (product, no handshake)
// Parameters: W, K, CORR (C = the correction constant of K when CORR = 1; OUT_W = 2*W)
//
// A W-bit magnitude holds |-2^(W-1)| = 2^(W-1), so the most negative operand needs no extra
// bit. The magnitude product is at most 2^(2W-2) + C, inside OUT_W bits after negation.
//
// Parameterised replay cell (harness.md 0.3). Below the parameter list this is the reviewed
// module hw/rtl/mul_or_sm.sv unchanged (tests/test_param_cells.py checks the text);
// only the parameters differ: the harness sets K and CORR, and C is a localparam looked
// up from K (model/approx_mul.py::correction("sm", K) at W = 8, for K = 0..8; the twin
// refuses any other point). It stands for the per-variant copies in cells/gen/.

module mul_or_sm_kc #(
    parameter  int W     = 8,     // operand bits (the C table below is for W = 8)
    parameter  int K     = 4,     // low columns reduced by OR (0: exact multiplier)
    parameter  int CORR  = 0,     // 1: add C when a != 0 and b != 0
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  // Correction constant: the rounded mean shortfall on uniform operands at this K
  // (contract assumption A2); 0 without correction and for K <= 2.
  localparam int C = (CORR == 0) ? 0 :
                     (K == 3) ? 1 : (K == 4) ? 3 : (K == 5) ? 11 :
                     (K == 6) ? 33 : (K == 7) ? 90 : (K == 8) ? 178 : 0;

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

endmodule : mul_or_sm_kc
