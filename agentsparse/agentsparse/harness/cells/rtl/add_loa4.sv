// Module:     add_loa4
// Function:   Lower-part-OR adder (Mahdiani et al., IEEE TCAS-I 2010): the L = 4 low sum
//             bits are a | b, bit by bit; the high part is an exact signed adder whose
//             carry-in is a[L-1] & b[L-1]. One growth bit, as add_exact.
// Golden:     model/add_loa4.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             sum [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits; OUT_W = W+1 and L = 4 OR-ed low
//             bits, L < W, derived)

module add_loa4 #(
    parameter  int W     = 8,     // operand bits
    localparam int OUT_W = W + 1  // sum bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam int L = 4;  // low bits replaced by OR
  localparam int HI_W = OUT_W - L;  // bits of the exact high part

  logic [   L-1:0] lo;  // approximate low part
  logic            cin;  // carry into the high part
  logic [HI_W-1:0] hi;  // exact high part with growth bit

  assign lo  = a[L-1:0] | b[L-1:0];
  assign cin = a[L-1] & b[L-1];
  // High parts sign-extended by one bit (HI_W = W - L + 1); the sum modulo 2^HI_W is the
  // two's complement result.
  assign hi  = {a[W-1], a[W-1:L]} + {b[W-1], b[W-1:L]} + HI_W'(cin);
  assign y   = {hi, lo};

endmodule : add_loa4
