// Module:     add_seg
// Function:   Segmented (carry-cut) adder: the carry chain is cut every S bits, so each low
//             S-bit segment is a + b modulo 2^S with carry-in 0 and its carry-out dropped; the
//             top segment (bits from the last cut up to the growth bit) is an exact signed add.
// Golden:     model/add_seg.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             sum [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits, OUT_W = W+1 derived; cell
//             parameter S = segment bits, 1 <= S <= W, set by the harness; S = W is exact)
//
// Cuts sit at S, 2S, ... below W: SEGS = (W-1)/S low segments, the top segment starts at
// bit TOP_LSB = SEGS*S. Re-derived from an earlier cell by the same author,
// arith_cell_add_carry_skip_8 (Apache-2.0: four 8-bit segments of a 32-bit wrapping
// add); that cell's name was wrong, a carry-skip adder is exact.

module add_seg #(
    parameter  int W     = 8,     // operand bits
    parameter  int S     = 4,     // bits per carry-isolated segment
    localparam int OUT_W = W + 1  // sum bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  if (S < 1 || S > W) begin : g_s_check
    $error("add_seg: S must satisfy 1 <= S <= W");
  end

  localparam int SEGS = (W - 1) / S;  // low segments whose carry-out is dropped
  localparam int TOP_LSB = SEGS * S;  // first bit of the exact top segment
  localparam int TOP_W = OUT_W - TOP_LSB;  // top segment bits, growth bit included

  for (genvar k = 0; k < SEGS; k++) begin : g_seg
    // S-bit sum in an S-bit context: the carry out of the segment is dropped.
    assign y[k*S+:S] = a[k*S+:S] + b[k*S+:S];
  end

  // Top segment sign-extended by one bit; its sum modulo 2^TOP_W is the signed result.
  assign y[OUT_W-1:TOP_LSB] = TOP_W'({a[W-1], a[W-1:TOP_LSB]}) + TOP_W'({b[W-1], b[W-1:TOP_LSB]});

endmodule : add_seg
