// Module:     unsized_based_magic
// Function:   Stress fixture: an unsized based literal with a magic value.
// Golden:     model/stress.py::unsized_based_magic
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module unsized_based_magic #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  assign y = a ^ 'h5A;
endmodule
