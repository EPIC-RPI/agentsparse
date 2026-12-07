// Module:     b29_shift
// Function:   Arithmetic shift right of a signed value.
// Golden:     model/snip.py::b29_shift
// Latency:    combinational
// Interfaces: a [level]: a; sh [level]: sh; y [level]: y
// Parameters: W

module b29_shift #(
    parameter int W = 8  // width
) (
    input  logic signed [W-1:0] a,
    input  logic        [  2:0] sh,
    output logic signed [W-1:0] y
);

  assign y = a >> sh;

endmodule
