// Module:     s4_names_flag
// Function:   Lint fixture, hardware-style v1.3 S4: a register without `_q`, a register
//             loaded from the `_d` of another stem, a `_d` that is a register, a `_q`
//             driven by an assign.
// Golden:     model/demo.py::s4_names_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s4_names_flag #(
    parameter int unsigned W = 8  // data width
) (
    input  logic         clk,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] stage, cnt_q, next_d, hold_d, wire_q;

  assign next_d = a;
  assign wire_q = a;  // S4

  always_ff @(posedge clk) begin
    stage  <= a;  // S4
    cnt_q  <= next_d;  // S4
    hold_d <= a;  // S4
  end

  assign y = stage ^ cnt_q ^ hold_d ^ wire_q;
endmodule
