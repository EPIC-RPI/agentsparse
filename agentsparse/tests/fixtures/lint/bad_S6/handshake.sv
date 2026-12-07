// Module:     handshake
// Function:   Lint fixture: valid depends on ready; a _rdy port.
// Golden:     model/demo.py::handshake
// Latency:    combinational
// Interfaces: see the port list (lint fixture)
// Parameters: none

module handshake (
    input  logic in_valid,
    output logic in_ready,
    input  logic in_data,
    output logic out_valid,
    input  logic out_ready,
    output logic out_data,
    output logic side_rdy
);
  assign out_valid = in_valid && out_ready;
  assign in_ready  = out_ready;
  assign out_data  = in_data;
  assign side_rdy  = out_ready;
endmodule
