// Module:     mul_udm
// Function:   Signed 8x8 multiplier built from the under-designed 2x2 block of Kulkarni,
//             Gupta and Ercegovac (VLSI Design 2011): the block returns 7 instead of 9 for
//             3 * 3 and is exact otherwise; the sixteen block products of the operand
//             magnitudes are summed exactly and the sign is applied last.
// Golden:     model/mul_udm.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits, must be 8; OUT_W = 2*W derived)
//
// The block composition of the paper (4x4 from four 2x2 blocks, 8x8 from four 4x4 blocks,
// exact adders throughout) equals the flat sum of all 2x2 block products at their weights,
// which is what is written here.

module mul_udm #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam int DIGITS = W / 2;  // 2-bit digits per operand magnitude
  localparam int DEFINED_W = 8;  // the only operand width the sidecar and twin define

  if (W != DEFINED_W) begin : g_width_check
    $error("mul_udm is defined for W = 8 only");
  end

  // The 2x2 block: exact product except 3 * 3 -> 7 (three output bits instead of four).
  function automatic logic [2:0] udm2(input logic [1:0] x, input logic [1:0] z);
    logic [2:0] p;  // 2x2 product modulo 8: exact except for 3 * 3, replaced below
    p = x * z;
    // if/else, not ?: after return: yosys does not parse a conditional return expression
    if (x == 2'd3 && z == 2'd3) udm2 = 3'd7;
    else udm2 = p;
  endfunction

  logic neg;  // result sign
  logic [W-1:0] mag_a, mag_b;  // operand magnitudes; 2^(W-1) fits in W unsigned bits
  logic [OUT_W-1:0] mag_y;  // approximate magnitude product

  assign neg   = a[W-1] ^ b[W-1];
  assign mag_a = a[W-1] ? -a : a;
  assign mag_b = b[W-1] ? -b : b;

  always_comb begin
    mag_y = '0;
    for (int i = 0; i < DIGITS; i++) begin
      for (int j = 0; j < DIGITS; j++) begin
        mag_y = mag_y + (OUT_W'(udm2(mag_a[2*i+:2], mag_b[2*j+:2])) << (2 * (i + j)));
      end
    end
  end

  assign y = neg ? -mag_y : mag_y;

endmodule : mul_udm
