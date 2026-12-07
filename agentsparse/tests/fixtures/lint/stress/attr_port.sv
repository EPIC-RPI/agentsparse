// Module:     attr_port
// Function:   Stress fixture: an attribute on an input port after an output port (valid depends on ready).
// Golden:     model/stress.py::attr_port
// Latency:    combinational
// Interfaces: in [stream]: in_valid, in_ready; out [stream]: out_valid, out_ready
// Parameters: none

module attr_port (
    input  logic            in_valid,
    output logic            in_ready,
    output logic            out_valid,
    (* keep *) input  logic out_ready
);
  assign out_valid = in_valid & out_ready;
  assign in_ready  = out_ready;
endmodule
