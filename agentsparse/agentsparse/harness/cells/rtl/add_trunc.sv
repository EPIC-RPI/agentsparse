// Module:     add_trunc
// Function:   Operand-truncation adder: the K least significant bits of both operands are
//             cleared before an exact signed add with one growth bit, so the K low sum bits
//             are zero and the sum always rounds towards minus infinity.
// Golden:     model/add_trunc.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             sum [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits, OUT_W = W+1 derived; cell
//             parameter K = cleared low bits, 0 <= K < W, set by the harness)
//
// Re-derived from an earlier cell by the same author, arith_cell_add_truncated_lsb_4 (Apache-2.0),
// a 32-bit wrapping cell with K fixed at 4; here signed, with a growth bit, K settable.

module add_trunc #(
    parameter  int W     = 8,     // operand bits
    parameter  int K     = 4,     // low operand bits cleared before the add
    localparam int OUT_W = W + 1  // sum bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  if (K < 0 || K >= W) begin : g_k_check
    $error("add_trunc: K must satisfy 0 <= K < W");
  end

  localparam logic [W-1:0] KEEP = ~W'((1 << K) - 1);  // ones above the K cleared bits

  logic [W-1:0] a_t, b_t;  // operands with their K low bits cleared

  assign a_t = a & KEEP;
  assign b_t = b & KEEP;
  // Both operands signed, so the context width (OUT_W) sign-extends them before the add.
  assign y   = $signed(a_t) + $signed(b_t);

endmodule : add_trunc
