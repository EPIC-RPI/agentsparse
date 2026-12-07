// Checker:    asp_prove_reset
// Function:   The reset assumption of a proof (asp prove binds it to the module under
//             proof): synchronous active-low reset is asserted in the first cycle and
//             free afterwards, so a proof also covers resets in the middle of a run.

// A checker's own registers start from declared values (a proof needs a defined first
// state and has no reset of its own); its formal-only parameters are unused in
// simulation.
/* verilator lint_off PROCASSINIT */
/* verilator lint_off UNUSEDPARAM */
module asp_prove_reset (
    input logic clk,
    input logic rst_n
);

  logic first_q = 1'b1;  // the first cycle of the proof

  always_ff @(posedge clk) first_q <= 1'b0;

  always_comb begin
    if (first_q) m_reset : assume (!rst_n);
  end

endmodule
/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on PROCASSINIT */
