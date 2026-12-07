// Module:     inside_expr
// Function:   Stress fixture: the inside operator in an expression.
// Golden:     model/stress.py::inside_expr
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module inside_expr #(
    parameter int W = 8,  // payload width
    parameter int LO = 0,  // value cleared
    parameter int HI = 1   // value cleared
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  assign y = (a inside {LO, HI}) ? '0 : a;
endmodule
