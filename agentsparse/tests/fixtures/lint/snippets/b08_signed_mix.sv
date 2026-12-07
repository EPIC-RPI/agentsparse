// Module:     b08_signed_mix
// Function:   Signed weight times unsigned activation.
// Golden:     model/snip.py::b08_signed_mix
// Latency:    combinational
// Interfaces: w [level]: w; x [level]: x; y [level]: y
// Parameters: W

module b08_signed_mix #(
    parameter int W = 8  // width
) (
    input  logic signed [  W-1:0] w,
    input  logic        [  W-1:0] x,
    output logic signed [2*W-1:0] y
);

  assign y = w * x;

endmodule
