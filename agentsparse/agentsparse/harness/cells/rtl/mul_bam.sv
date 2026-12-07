// Module:     mul_bam
// Function:   Signed broken-array multiplier: the unsigned array of the operand magnitudes
//             keeps partial-product bit |a|[i] & |b|[j] only when row j >= H (horizontal
//             break) and column i + j >= V (vertical break); the kept bits are summed
//             exactly and the sign is applied last, so the magnitude never grows.
// Golden:     model/mul_bam.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits, OUT_W = 2*W derived; cell
//             parameters V = vertical break level, 0 <= V <= 2W-1, and H = horizontal
//             break level, 0 <= H <= W, set by the harness; V = H = 0 is exact)
//
// Written from the published description of the broken-array multiplier (Mahdiani et al.,
// IEEE TCAS-I 2010): leaving out the carry-save cells right of the vertical break and above
// the horizontal break removes exactly these partial-product bits. Signed operation by
// sign-magnitude conversion is an addition of this library (as in mul_udm).

module mul_bam #(
    parameter  int W     = 8,     // operand bits
    parameter  int V     = 6,     // partial-product columns i + j < V are left out
    parameter  int H     = 2,     // partial-product rows j < H are left out
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  if (V < 0 || V > OUT_W - 1 || H < 0 || H > W) begin : g_break_check
    $error("mul_bam: needs 0 <= V <= 2W-1 and 0 <= H <= W");
  end

  logic neg;  // result sign
  logic [W-1:0] mag_a, mag_b;  // operand magnitudes; 2^(W-1) fits in W unsigned bits
  logic [OUT_W-1:0] mag_y;  // sum of the kept partial-product bits

  assign neg   = a[W-1] ^ b[W-1];
  assign mag_a = a[W-1] ? -a : a;
  assign mag_b = b[W-1] ? -b : b;

  always_comb begin
    mag_y = '0;
    for (int j = 0; j < W; j++) begin
      for (int i = 0; i < W; i++) begin
        if (j >= H && i + j >= V) begin
          mag_y = mag_y + (OUT_W'(mag_a[i] & mag_b[j]) << (i + j));
        end
      end
    end
  end

  assign y = neg ? -mag_y : mag_y;

endmodule : mul_bam
