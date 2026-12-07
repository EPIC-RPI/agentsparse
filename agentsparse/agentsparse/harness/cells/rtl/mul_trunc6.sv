// Module:     mul_trunc6
// Function:   Truncated signed array multiplier: the Baugh-Wooley partial-product array of
//             a * b with every partial-product bit in the T = 6 least significant columns
//             left out, so those columns cost no logic. Always rounds towards minus infinity.
// Golden:     model/mul_trunc6.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits; OUT_W = 2*W and T = 6 dropped
//             columns, T <= W-1, derived)
//
// Baugh-Wooley form for W-bit two's complement operands: row j < W-1 holds a[W-2:0] & b[j]
// at columns j..j+W-2 and ~(a[W-1] & b[j]) at column j+W-1; row W-1 holds
// ~(a[W-2:0] & b[W-1]) at columns W-1..2W-3 and a[W-1] & b[W-1] at column 2W-2; the
// constant 2^W + 2^(2W-1) completes the sum modulo 2^(2W). Only positive bits
// a[i] & b[j] (i, j < W-1) fall in columns below T <= W-1, so truncation removes exactly
// those, and model/mul_trunc6.py states the same thing as "exact product minus them".

module mul_trunc6 #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam int T = 6;  // dropped least significant columns
  localparam logic [OUT_W-1:0] BW_CONST = (OUT_W'(1) << W) | (OUT_W'(1) << (OUT_W - 1));

  logic [OUT_W-1:0] row[W];  // partial-product rows, already shifted to their columns

  for (genvar j = 0; j < W - 1; j++) begin : g_row
    // In row j, operand bit i lands in column i + j: bits i < T - j are dropped.
    localparam int DROP = (T > j) ? T - j : 0;
    localparam logic [W-2:0] KEEP = ~((W - 1)'((1 << DROP) - 1));
    logic [W-2:0] pp;
    assign pp = a[W-2:0] & {(W - 1) {b[j]}} & KEEP;
    assign row[j] = OUT_W'({~(a[W-1] & b[j]), pp}) << j;
  end

  assign row[W-1] = OUT_W'({a[W-1] & b[W-1], ~(a[W-2:0] &{(W - 1) {b[W-1]}})}) << (W - 1);

  always_comb begin
    y = BW_CONST;
    for (int j = 0; j < W; j++) y = y + row[j];
  end

endmodule : mul_trunc6
