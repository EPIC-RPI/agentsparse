// Module:     concat_lhs
// Function:   Stress fixture: a concatenation on the left of a continuous assignment.
// Golden:     model/stress.py::concat_lhs
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module concat_lhs #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [W-1:0] y
);
  logic c;
  assign {c, y} = {1'b0, a} + {1'b0, b};
endmodule
