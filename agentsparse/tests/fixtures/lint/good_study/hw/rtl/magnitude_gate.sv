// Module:     magnitude_gate
// Function:   Passes an element whose magnitude is at least the threshold and replaces
//             any other element with zero; keep says which happened.
// Golden:     model/sparsify.py::gate
// Latency:    combinational
// Interfaces: in_data, threshold (inputs, no handshake: the parent's stream qualifies
//             them); out_data, keep (outputs, valid whenever the inputs are)
// Parameters: DATA_W
//
// The magnitude is formed one bit wider than DATA_W so that the most negative element,
// whose magnitude does not fit in DATA_W bits, compares correctly and always survives.

`include "params.svh"

module magnitude_gate (
    input  logic signed [`DATA_W-1:0] in_data,
    input  logic        [`DATA_W-2:0] threshold,  // a non-negative magnitude
    output logic signed [`DATA_W-1:0] out_data,
    output logic                      keep
);

  logic [`DATA_W:0] wide;  // in_data sign-extended by one bit
  logic [`DATA_W:0] magnitude;  // |in_data|, exact for every DATA_W-bit value

  always_comb begin
    wide      = {in_data[`DATA_W-1], in_data};
    magnitude = in_data[`DATA_W-1] ? -wide : wide;
    keep      = magnitude >= {2'b00, threshold};
    out_data  = keep ? in_data : '0;
  end

endmodule
