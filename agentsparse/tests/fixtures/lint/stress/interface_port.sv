// Module:     interface_port
// Function:   Stress fixture: an interface port with a modport.
// Golden:     model/stress.py::interface_port
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module interface_port #(
    parameter int W = 8  // payload width
) (
    stream_if.src        s,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  assign s.data = a;
  assign y = s.data;
endmodule
