// Module:     mul_mitchell
// Function:   Signed Mitchell logarithmic multiplier: each operand magnitude becomes
//             log2 ~ k + x (k = leading-one position, x = the bits below it as a fraction),
//             the two logs are added, and the antilog (1 + fraction) << characteristic is
//             the product magnitude; the sign is applied last. Never above |a * b|.
// Golden:     model/mul_mitchell.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits; OUT_W = 2*W derived)
//
// Written from Mitchell's published algorithm (IRE Trans. Electronic Computers, 1962). The
// fraction keeps F = W-1 bits, enough for every bit below the leading one, so the only error
// is Mitchell's own (log2(1 + x) ~ x); the antilog shift is exact. A carry out of the
// fraction sum moves into the characteristic, which is Mitchell's second case
// (x1 + x2 >= 1 gives 2^(k1+k2+1) * (x1 + x2)) without a separate branch.

module mul_mitchell #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam int F = W - 1;  // fraction bits of a logarithm
  localparam int KW = $clog2(W);  // bits of a leading-one position 0..W-1
  localparam int LOG_W = KW + F;  // bits of one logarithm {k, x}
  localparam int SUM_W = LOG_W + 1;  // bits of the sum of two logarithms
  localparam int CH_W = SUM_W - F;  // bits of the characteristic of the sum
  localparam int ANT_W = OUT_W + F;  // antilog before dropping the F fraction bits

  logic neg;  // result sign
  logic [W-1:0] mag_a, mag_b;  // operand magnitudes; 2^(W-1) fits in W unsigned bits
  logic [KW-1:0] k_a, k_b;  // leading-one positions
  logic [F-1:0] frac_a, frac_b;  // the bits below the leading one, as an F-bit fraction
  logic [SUM_W-1:0] log_sum;  // sum of the two logarithms
  logic [ CH_W-1:0] chr;  // characteristic of the sum
  logic [ANT_W-1:0] ant;  // (1 + fraction) << characteristic, F fraction bits still on
  logic [OUT_W-1:0] mag_y;  // approximate magnitude product

  assign neg   = a[W-1] ^ b[W-1];
  assign mag_a = a[W-1] ? -a : a;
  assign mag_b = b[W-1] ? -b : b;

  // Leading-one detectors: the highest set bit wins (a zero magnitude gives 0, handled below).
  always_comb begin
    k_a = '0;
    k_b = '0;
    for (int i = 0; i < W; i++) begin
      if (mag_a[i]) k_a = KW'(i);
      if (mag_b[i]) k_b = KW'(i);
    end
  end

  // Shifting the leading one up to bit F leaves the fraction in the F bits below it.
  assign frac_a  = F'(mag_a << (KW'(F) - k_a));
  assign frac_b  = F'(mag_b << (KW'(F) - k_b));
  assign log_sum = SUM_W'({k_a, frac_a}) + SUM_W'({k_b, frac_b});
  assign chr     = log_sum[SUM_W-1:F];
  assign ant     = ANT_W'({1'b1, log_sum[F-1:0]}) << chr;
  assign mag_y   = (mag_a == '0 || mag_b == '0) ? '0 : OUT_W'(ant >> F);
  assign y       = neg ? -mag_y : mag_y;

endmodule : mul_mitchell
