// Simulation only: asp_sim_assert_ctl (agentsparse.verify.portchk binds it into the module
// a cocotb run drives; never a source of a design, never read by a proof)
// Function:   Verilator's assertions are off from time 0 until the falling edge after the
//             first rising edge that samples rst_n low. Before a reset edge, registers hold
//             the simulator's random start values (a cell reset that is a synchronizer
//             flop, a soft-reset register), and an assertion, or a checker armed by a
//             random low on rst_n, would judge them. From then on every assertion of the
//             run is live (study and library property files, the port stream checkers,
//             vendored cells' ASSERT macros), the rest of the reset and the first cycle
//             after it included; a reset later in the run changes nothing here. A run in
//             which no edge sampled rst_n low prints "assertions stayed off" at the end:
//             none of its assertions was checked.

// The switch's registers start from declared values (it must work before any reset).
/* verilator lint_off PROCASSINIT */
module asp_sim_assert_ctl (
    input logic clk,
    input logic rst_n
);

  logic low_q = 1'b0;  // a rising edge sampled rst_n low
  logic on_q = 1'b0;  // the assertions are on

  initial $assertoff;

  always @(posedge clk) begin
    if (!rst_n) low_q <= 1'b1;
  end

  always @(negedge clk) begin
    if (low_q && !on_q) begin
      on_q <= 1'b1;
      $asserton;
    end
  end

  final begin
    if (!on_q) $display("asp_sim_assert_ctl: assertions stayed off (no clock edge sampled rst_n low)");
  end

endmodule
/* verilator lint_on PROCASSINIT */
