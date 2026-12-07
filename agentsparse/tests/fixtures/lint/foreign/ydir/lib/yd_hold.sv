// Module:     yd_hold
// Function:   One reset register.
// Golden:     model/fixture.py::yd_hold
// Latency:    1 cycle
// Interfaces: in [level]: d; out [level]: q
// Parameters: none

module yd_hold (
    input  logic clk,
    input  logic rst_n,
    input  logic d,
    output logic q
);

  logic q_q;  // the registered bit

  always_ff @(posedge clk) begin
    if (!rst_n) q_q <= 1'b0;
    else q_q <= d;
  end

  assign q = q_q;

endmodule
