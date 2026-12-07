// Module:     b06_trunc
// Function:   Product of a and b.
// Golden:     model/snip.py::b06_trunc
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; y [level]: y
// Parameters: W

module b06_trunc #(
    parameter int W = 8  // width
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [W-1:0] y
);

  logic [2*W-1:0] prod;  // full product

  assign prod = a * b;
  assign y    = prod;

endmodule
