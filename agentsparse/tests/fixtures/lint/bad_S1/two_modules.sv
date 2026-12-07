// Module:     two_modules
// Function:   Lint fixture: a second module in the file breaks S1.
// Golden:     model/demo.py::two_modules
// Latency:    combinational
// Interfaces: see the port list (lint fixture)
// Parameters: none

module two_modules (
    input  logic a,
    output logic y
);
  assign y = a;
endmodule

module extra (
    input  logic a,
    output logic y
);
  assign y = a;
endmodule
