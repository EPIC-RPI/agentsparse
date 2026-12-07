// Module:     clock_names
// Function:   Lint fixture: clock not named clk, active-high reset.
// Golden:     model/demo.py::clock_names
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module clock_names (
    input  logic clock,
    input  logic rst,
    input  logic a,
    output logic y
);
  logic a_q;

  always_ff @(posedge clock) begin
    if (rst) a_q <= 1'b0;
    else a_q <= a;
  end

  assign y = a_q;
endmodule
