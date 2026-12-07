// Module:     b28_undriven
// Function:   Splits a word into high and low halves.
// Golden:     model/snip.py::b28_undriven
// Latency:    combinational
// Interfaces: a [level]: a; hi [level]: hi; lo [level]: lo
// Parameters: W

module b28_undriven #(
    parameter int W = 8  // half width
) (
    input  logic [2*W-1:0] a,
    output logic [  W-1:0] hi,
    output logic [  W-1:0] lo
);

  assign lo = a[W-1:0];

endmodule
