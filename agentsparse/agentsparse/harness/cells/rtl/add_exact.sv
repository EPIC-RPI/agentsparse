// Module:     add_exact
// Function:   Exact signed adder: y = a + b with one growth bit, so it never overflows.
//             The baseline for approximate adder cells.
// Golden:     model/add_exact.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             sum [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits; OUT_W = W+1 derived)

module add_exact #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = W + 1  // sum bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  // Both operands signed, so the context width (OUT_W) sign-extends them before the add.
  assign y = $signed(a) + $signed(b);

endmodule : add_exact
