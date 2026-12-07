// Checker:    asp_prove_rst_ni
// Function:   The cell-reset assumption of a proof (asp prove binds it beside
//             asp_prove_reset to a module with an rst_ni port): rst_ni is what the
//             shell's register makes of rst_n (harness/reset.py), equal to rst_n in every
//             cycle: the shells drive both from one flop (op_control's and mp_control's
//             synchronizer output, op_soft_reset's unit reset), and the benches mirror
//             rst_n onto rst_ni in the same cycle (harness/reset.py::follow). Without it
//             the proof would treat the vendored cells' asynchronous reset as a free
//             input.

// clk is unused: the assumption holds in every cycle; the port keeps the bind line the
// same shape as asp_prove_reset's.
/* verilator lint_off UNUSEDSIGNAL */
module asp_prove_rst_ni (
    input logic clk,
    input logic rst_n,
    input logic rst_ni
);

  always_comb begin
    m_rst_ni : assume (rst_ni == rst_n);
  end

endmodule
/* verilator lint_on UNUSEDSIGNAL */
