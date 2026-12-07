// Module:     no_latency
// Function:   Lint fixture: the header has no Latency tag (S2).
// Golden:     model/demo.py::no_latency
// Interfaces: a (input); y (output)
// Parameters: none

module no_latency (
    input  logic a,
    output logic y
);
  assign y = a;
endmodule
