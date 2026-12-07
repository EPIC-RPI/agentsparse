// Module:     abs_mag
// Function:   Magnitude of one signed element. The result is one bit wider than the
//             element (MAG_W = DATA_W + 1) so the magnitude of the most negative value fits.
// Golden:     model/sparsify.py::magnitude
// Latency:    combinational
// Interfaces: value [level]: value (signed element in, no handshake);
//             magnitude [level]: mag (unsigned magnitude out)
// Parameters: DATA_W, MAG_W

`include "params.svh"

// Leaf modules take module parameters (defaults from params.svh, the study's point);
// the top passes the generated values down, so the module can be reused at other sizes.
module abs_mag #(
    parameter int DATA_W = `DATA_W,  // element bits
    parameter int MAG_W  = `MAG_W    // magnitude bits (DATA_W + 1)
) (
    input  logic signed [DATA_W-1:0] value,
    output logic        [ MAG_W-1:0] mag
);

  logic signed [MAG_W-1:0] wide;  // value sign-extended to MAG_W bits

  always_comb begin
    wide = MAG_W'(value);
    mag  = wide[MAG_W-1] ? MAG_W'(-wide) : MAG_W'(wide);
  end

endmodule
