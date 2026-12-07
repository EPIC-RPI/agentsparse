// Module:     s13_int_flag
// Function:   Lint fixture: an `int` variable holding data is a signed value like any
//             other: compared with an unsigned operand, or shifted with `>>`, it is
//             an S13 finding (only a loop index is exempt).
// Golden:     model/demo.py::s13_int_flag
// Latency:    0 (combinational)
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s13_int_flag #(
    parameter int unsigned W  = 8,  // operand width
    parameter int unsigned SW = 4   // shift-amount width
) (
    input  logic signed [ W-1:0] a,
    input  logic        [ W-1:0] b,
    input  logic        [SW-1:0] s,
    output logic                 lt,
    output logic signed [ W-1:0] shr,
    output logic                 le
);
  int x;  // a sign-extended copy of a
  assign x   = int'(a);
  assign lt  = (x < b);  // S13
  assign shr = W'(x >> s);  // S13
  assign le  = (int'(a) <= b);  // S13
endmodule
