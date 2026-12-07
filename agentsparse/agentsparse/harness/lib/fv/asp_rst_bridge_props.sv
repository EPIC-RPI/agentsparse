// Properties: asp_rst_bridge (asp prove --library asp_rst_bridge; live assertions in
//             every simulation that instantiates it).
//
// rst_ni is rst_n one cycle late, through the flop: low on every edge after a cycle with
// rst_n low, high on every edge after a cycle with rst_n high. Covers: a release (rst_n
// high while rst_ni is still low, the cycle a vendored cell is still in reset) and a
// reset in the middle of a run.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_rst_bridge_props (
    input logic clk,
    input logic rst_n,
    input logic rst_ni
);

  // two edges have passed (seen_q after the first, armed_q after the second): checked
  // from the third. A simulation whose random start leaves clk at 0 has an edge at
  // time 0 that not every process sees (spa_dot at ASP_SEED=2, 2026-11-23: this
  // checker counted it, the flop it watches did not), so the first edge is not
  // trusted; a proof loses nothing but one cycle.
  logic seen_q = 1'b0;
  logic armed_q = 1'b0;
  logic prev_q = 1'b0;

  always_ff @(posedge clk) begin
    seen_q <= 1'b1;
    armed_q <= seen_q;
    prev_q <= rst_n;
  end

  always @(posedge clk) begin  // sampled at the edge, as the module samples rst_n
    if (armed_q) begin
      a_follows : assert (rst_ni == prev_q);
      c_release : cover (rst_n && !rst_ni);
      c_mid_run_reset : cover (!rst_n && rst_ni);
    end
  end

endmodule

bind asp_rst_bridge asp_rst_bridge_props u_props (.*);
/* verilator lint_on PROCASSINIT */
