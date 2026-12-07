// Module:     golden_tag
// Function:   Lint fixture: a Golden tag that is not model/<file>.py::<function>.
// Golden:     sparsify.py::gate
// Latency:    combinational
// Interfaces: see the port list (lint fixture)
// Parameters: none

module golden_tag (
    input  logic a,
    output logic y
);
  assign y = a;
endmodule
