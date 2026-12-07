// Module:     b07_lost_carry
// Function:   Sum of a and b, full precision.
// Golden:     model/snip.py::b07_lost_carry
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; y [level]: y
// Parameters: W

module b07_lost_carry #(
    parameter int W = 8  // width
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [  W:0] y
);

  logic [W-1:0] sum;  // a + b

  assign sum = a + b;
  assign y   = {1'b0, sum};

endmodule
