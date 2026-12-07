// Properties: kept_counter (asp prove kept_counter; live assertions in every simulation)
// prove:
// prove:      COUNT_W=8
//
// count is the number of kept transfers since reset, wrapping at 2^COUNT_W (the
// contract): a shadow counter of the full port width counts them, and the two agree in
// every cycle after a reset. A counter narrower than its port fails here at any width,
// although no testbench reaches 2^16 kept elements.

module kept_counter_props #(
    parameter int unsigned W = 1  // count bits
) (
    input logic         clk,
    input logic         rst_n,
    input logic         in_valid,
    input logic         in_ready,
    input logic         in_keep,
    input logic [W-1:0] count
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset edge has passed
  /* verilator lint_on PROCASSINIT */
  logic [W-1:0] shadow_q;  // kept transfers since reset, modulo 2^W

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) shadow_q <= '0;
    else if (in_valid && in_ready && in_keep) shadow_q <= shadow_q + 1'b1;
  end

  always_comb begin
    // outside reset only: a cell with an asynchronous reset (PULP's counter) clears in
    // the reset cycle itself, the shadow at its end
    if (seen_q && rst_n) a_count : assert (count == shadow_q);
    if (seen_q && rst_n) c_kept : cover (in_valid && in_ready && in_keep);
  end

endmodule

bind kept_counter kept_counter_props #(.W($bits(count))) u_props (.*);
