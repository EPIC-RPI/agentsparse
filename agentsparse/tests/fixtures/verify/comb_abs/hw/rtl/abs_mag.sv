// Module:     abs_mag
// Function:   Magnitude of one signed element, one bit wider than the element.
// Golden:     model/absval.py::magnitude
// Latency:    combinational
// Interfaces: value (signed element in), mag (unsigned magnitude out); no handshake
// Parameters: DATA_W, MAG_W

`include "params.svh"

module abs_mag (
    input  logic signed [`DATA_W-1:0] value,
    output logic        [ `MAG_W-1:0] mag
);

  logic signed [`MAG_W-1:0] wide;  // value sign-extended to MAG_W bits

  always_comb begin
    wide = `MAG_W'(value);
    mag  = wide[`MAG_W-1] ? `MAG_W'(-wide) : `MAG_W'(wide);
  end

endmodule
