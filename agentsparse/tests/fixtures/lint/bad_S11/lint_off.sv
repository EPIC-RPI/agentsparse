// Module:     lint_off
// Function:   Lint fixture: a lint_off pragma without a reason.
// Golden:     model/demo.py::lint_off
// Latency:    combinational
// Interfaces: see the port list (lint fixture)
// Parameters: none

module lint_off (
    input  logic a,
    input  logic b,
    output logic y
);
  // verilator lint_off UNUSEDSIGNAL
  logic spare;
  // verilator lint_on UNUSEDSIGNAL
  assign spare = b;
  assign y = a;
endmodule
