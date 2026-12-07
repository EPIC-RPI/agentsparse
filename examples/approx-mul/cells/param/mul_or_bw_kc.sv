// Module:     mul_or_bw_kc
// Function:   Signed lower-OR approximate multiplier over the Baugh-Wooley array: the
//             columns >= K are summed exactly, each column < K is the OR of its bits (no
//             carry out), and C is added when both operands are non-zero.
// Golden:     cells/param/or_kc.py::mul_or_bw_kc (model/approx_mul.py::mul_or_bw)
// Latency:    combinational
// Interfaces: a, b (two's complement operands, no handshake); y (product, no handshake)
// Parameters: W, K, CORR (C = the correction constant of K when CORR = 1; OUT_W = 2*W)
//
// Baugh-Wooley form for W-bit two's complement operands: row j < W-1 holds a[W-2:0] & b[j]
// at columns j..j+W-2 and ~(a[W-1] & b[j]) at column j+W-1; row W-1 holds
// ~(a[W-2:0] & b[W-1]) at columns W-1..2W-3 and a[W-1] & b[W-1] at column 2W-2; the
// constant 2^W + 2^(2W-1) completes the sum modulo 2^(2W). For K <= W-1 only the positive
// bits a[i] & b[j] fall in the OR-reduced columns; at K = W column W-1 also holds the two
// inverted bits, so even a zero operand loses 2^(W-1) (decisions.md, 2026-11-20).
//
// Parameterised replay cell (harness.md 0.3). Below the parameter list this is the reviewed
// module hw/rtl/mul_or_bw.sv unchanged (tests/test_param_cells.py checks the text);
// only the parameters differ: the harness sets K and CORR, and C is a localparam looked
// up from K (model/approx_mul.py::correction("bw", K) at W = 8, for K = 0..8; the twin
// refuses any other point). It stands for the per-variant copies in cells/gen/.

module mul_or_bw_kc #(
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
                     (K == 6) ? 33 : (K == 7) ? 90 : (K == 8) ? 349 : 0;

  // Columns 0..K-1: the OR-reduced part of the array.
  localparam logic [OUT_W-1:0] LOW_MASK = OUT_W'((1 << K) - 1);
  // The Baugh-Wooley constant, at columns W and 2W-1 (never below K).
  localparam logic [OUT_W-1:0] BW_CONST = (OUT_W'(1) << W) | (OUT_W'(1) << (OUT_W - 1));

  logic [OUT_W-1:0] row[W];  // partial-product rows, shifted to their columns
  logic [OUT_W-1:0] high_sum;  // exact sum of every row bit in columns >= K
  logic [OUT_W-1:0] low_or;  // per column < K: OR of the row bits in that column
  logic nonzero;  // both operands non-zero: the correction applies

  for (genvar j = 0; j < W - 1; j++) begin : g_row
    assign row[j] = OUT_W'({~(a[W-1] & b[j]), a[W-2:0] & {(W - 1) {b[j]}}}) << j;
  end
  assign row[W-1] = OUT_W'({a[W-1] & b[W-1], ~(a[W-2:0] &{(W - 1) {b[W-1]}})}) << (W - 1);

  always_comb begin
    high_sum = BW_CONST;
    low_or   = '0;
    for (int j = 0; j < W; j++) begin
      high_sum = high_sum + (row[j] & ~LOW_MASK);  // columns >= K: adders
      low_or   = low_or | (row[j] & LOW_MASK);  // columns < K: one OR per column
    end
    nonzero = (|a) & (|b);
    // high_sum is zero in columns < K, so adding low_or there produces no carry; only the
    // correction constant can carry into column K.
    y = high_sum + low_or + (nonzero ? OUT_W'(C) : '0);
  end

endmodule : mul_or_bw_kc
