// Fixture: one of each operator family, combinational, small enough to evaluate on every
// input (a, b: 4 bits; s: 2 bits).
module fx_ops (
    input  logic [3:0] a,
    input  logic [3:0] b,
    input  logic [1:0] s,
    output logic [7:0] y_arith,
    output logic [3:0] y_bits,
    output logic [5:0] y_cmp,
    output logic [3:0] y_case,
    output logic [7:0] y_shift,
    output logic [7:0] y_cat
);
  logic signed [4:0] sa, sb;
  logic [3:0] sum4;  // a named intermediate: cones stop here
  assign sum4 = a + b;
  assign sa = $signed({a[3], a});
  assign sb = $signed({b[3], b});
  assign y_arith = 8'(a + b) ^ 8'(a - b) ^ 8'(a * b) ^ 8'(-a) ^ 8'(sa * sb) ^ 8'(b != 0 ? a / b : 4'd0)
                   ^ 8'(b != 0 ? a % b : 4'd0);
  assign y_bits = ((a & b) | (~a ^ b) | {|a, &b, ^a, !b}) ^ sum4;
  assign y_cmp = {a < b, a <= b, a > b, a >= b, a == b, sa < sb};
  always_comb begin
    case (s)
      2'd0: y_case = a;
      2'd1: y_case = b;
      2'd2: y_case = a + 4'd3;
      default: y_case = s[0] ? b : a;
    endcase
  end
  assign y_shift = (8'(a) << b[1:0]) ^ (8'(a) >> s) ^ 8'(sa >>> b[1:0]) ^ 8'({a, b} >> s);
  assign y_cat = {a[1:0], b[3:2], {2{s[1]}}, 2'b10} ^ {4'(a[s+:2]), 4'd0};
endmodule
