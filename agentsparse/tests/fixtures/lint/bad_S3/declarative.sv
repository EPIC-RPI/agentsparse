// Module:     declarative
// Function:   Lint fixture: every construct S3 forbids.
// Golden:     model/demo.py::declarative
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module declarative (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    input  logic b,
    output logic y,
    output logic z,
    output logic w
);
  wire  ab;
  logic t_q;
  logic l;
  reg   r;

  assign ab = a & b;

  always_ff @(posedge clk) begin
    if (!rst_n) t_q <= 1'b0;
    else t_q <= t_q ^ ab;
  end

  always_comb begin
    if (a) l = b;
  end

  always @(*) r = a | b;

  initial w = 1'b0;

  assign y = t_q;
  assign z = l;
endmodule
