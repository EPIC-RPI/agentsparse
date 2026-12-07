// Module:     b05_child
// Function:   Inverter.
// Golden:     model/snip.py::b05_child
// Latency:    combinational
// Interfaces: x [level]: x; z [level]: z
// Parameters: none

module b05_child (
    input  logic x,
    output logic z
);

  assign z = !x;

endmodule
