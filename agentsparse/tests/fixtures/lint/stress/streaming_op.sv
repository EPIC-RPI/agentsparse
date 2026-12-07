// Module:     streaming_op
// Function:   Stress fixture: a streaming (bit-reverse) operator.
// Golden:     model/stress.py::streaming_op
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module streaming_op #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  assign y = {<<{a}};
endmodule
