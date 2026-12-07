// Properties: rstni_pair (a and b agree once a reset has passed)
// prove:
/* verilator lint_off PROCASSINIT */
module rstni_pair_props (
    input logic       clk,
    input logic       rst_n,
    input logic       tick,
    input logic [3:0] a,
    input logic [3:0] b
);
  logic seen_q = 1'b0;
  always_ff @(posedge clk) seen_q <= seen_q || !rst_n;
  always_comb begin
    if (seen_q && rst_n) a_same : assert (a == b);
    if (seen_q && rst_n) c_tick : cover (tick && a == 4'd3);
  end
endmodule
/* verilator lint_on PROCASSINIT */

bind rstni_pair rstni_pair_props u_props (.*);
