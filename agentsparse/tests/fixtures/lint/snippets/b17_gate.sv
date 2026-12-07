// Module:     b17_gate
// Function:   AND gate.
// Golden:     model/snip.py::b17_gate
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; y [level]: y
// Parameters: none

module b17_gate (
    input  logic a,
    input  logic b,
    output logic y
);

  assign y = a & b;

endmodule
