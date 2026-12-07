// Module:     nonansi_ports
// Function:   Stress fixture: non-ANSI port declarations (valid depends on ready).
// Golden:     model/stress.py::nonansi_ports
// Latency:    combinational
// Interfaces: in [stream]: in_valid, in_ready; out [stream]: out_valid, out_ready
// Parameters: none

module nonansi_ports (
    in_valid,
    in_ready,
    out_valid,
    out_ready
);
  input logic in_valid;
  output logic in_ready;
  output logic out_valid;
  input logic out_ready;
  assign out_valid = in_valid & out_ready;
  assign in_ready  = out_ready;
endmodule
