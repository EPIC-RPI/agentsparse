// Module:     code_select
// Function:   Registers a, b or c according to sel; the unused code 3 registers 0.
// Golden:     model/code_select.py::code_select
// Latency:    1 cycle
// Interfaces: sel, a, b, c in every cycle; y_q out one cycle later; no handshake
// Parameters: DATA_W
//
// PLANTED FAULT (fixture for asp gls): the default arm assigns 'x. Verilator, a two-state
// simulator, turns it into 0, so RTL simulation agrees with the golden model on code 3;
// synthesis takes 'x as a don't-care and reuses one of the other inputs, so the netlist
// does not. Lint-clean, testbench-clean, wrong in hardware.

`include "params.svh"

module code_select (
    input  logic               clk,
    input  logic               rst_n,
    input  logic [        1:0] sel,
    input  logic [`DATA_W-1:0] a,
    input  logic [`DATA_W-1:0] b,
    input  logic [`DATA_W-1:0] c,
    output logic [`DATA_W-1:0] y_q
);

  logic [`DATA_W-1:0] y_d;  // selected operand

  always_comb begin
    case (sel)
      2'd0:    y_d = a;
      2'd1:    y_d = b;
      2'd2:    y_d = c;
      default: y_d = 'x;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) y_q <= '0;
    else y_q <= y_d;
  end

endmodule
