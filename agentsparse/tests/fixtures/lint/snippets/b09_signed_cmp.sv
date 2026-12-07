// Module:     b09_signed_cmp
// Function:   Flags a signed value below a signed limit.
// Golden:     model/snip.py::b09_signed_cmp
// Latency:    combinational
// Interfaces: v [level]: v; lim [level]: lim; y [level]: y
// Parameters: W

module b09_signed_cmp #(
    parameter int W = 8  // width
) (
    input  logic signed [W-1:0] v,
    input  logic        [W-1:0] lim,
    output logic                y
);

  assign y = v < lim;

endmodule
