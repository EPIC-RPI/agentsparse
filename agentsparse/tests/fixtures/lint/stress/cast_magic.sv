// Module:     cast_magic
// Function:   Stress fixture: size casts and a magic number in the same expression.
// Golden:     model/stress.py::cast_magic
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module cast_magic #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [W-1:0] y
);
  assign y = W'(a) + W'(int'(b)) + 3;
endmodule
