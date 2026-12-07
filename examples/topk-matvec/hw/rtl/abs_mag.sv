// Module:     abs_mag
// Function:   Magnitude of one signed activation. MAG_W bits hold 0..MAX_MAG, so the
//             magnitude of the most negative value (-MAX_MAG) fits as an unsigned number.
// Golden:     model/topk_matvec.py::magnitude
// Latency:    combinational
// Interfaces: value (signed activation in), mag (unsigned magnitude out); no handshake
// Parameters: ACT_W, MAG_W

`include "params.svh"

module abs_mag (
    input  logic signed [`ACT_W-1:0] value,
    output logic        [`MAG_W-1:0] mag
);

  logic signed [`MAG_W-1:0] wide;  // value sign-extended to MAG_W bits

  always_comb begin
    wide = `MAG_W'(value);
    mag  = wide[`MAG_W-1] ? `MAG_W'(-wide) : `MAG_W'(wide);
  end

endmodule
