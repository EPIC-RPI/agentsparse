// Module:     ifdef_synthesis
// Function:   Stress fixture: an ifdef SYNTHESIS / else pair (simulation-only code in the else).
// Golden:     model/stress.py::ifdef_synthesis
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module ifdef_synthesis #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
`ifdef SYNTHESIS
  assign y = a;
`else
  always @(*) y = a;
`endif
endmodule
