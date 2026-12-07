// Module:     naming
// Function:   Lint fixture: registers without _q, a _q name driven combinationally.
// Golden:     model/demo.py::naming
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module naming (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y,
    output logic z
);
  logic toggle, toggle_d;
  logic alias_q;

  always_comb toggle_d = !toggle;

  always_ff @(posedge clk) begin
    if (!rst_n) toggle <= 1'b0;
    else toggle <= toggle_d;
  end

  assign alias_q = a;
  assign y = toggle;
  assign z = alias_q;
endmodule
