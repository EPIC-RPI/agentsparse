// Module:     ansi_shared_type
// Function:   Stress fixture: ANSI ports sharing one declaration (valid depends on ready).
// Golden:     model/stress.py::ansi_shared_type
// Latency:    combinational
// Interfaces: in [stream]: in_valid, in_ready; out [stream]: out_valid, out_ready
// Parameters: none

module ansi_shared_type (
    input  logic in_valid, out_ready,
    output logic in_ready, out_valid
);
  assign out_valid = in_valid & out_ready;
  assign in_ready  = out_ready;
endmodule
