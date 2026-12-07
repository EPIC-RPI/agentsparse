// Module:     mul_exact
// Function:   Exact signed multiplier: y = a * b, two's complement in and out. The
//             baseline cell of the replay harness.
// Golden:     model/mul_exact.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits; OUT_W = 2*W derived)
//
// Vivado maps an 8x8 product to LUTs on its own (measured: 65 LUT, 0 DSP out of context),
// so every cell is costed in the same fabric; replay.run flags a cost record with DSPs.

module mul_exact #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  // Both operands signed, so the context width (OUT_W) sign-extends them before the multiply.
  assign y = $signed(a) * $signed(b);

endmodule : mul_exact
