// Module:     magic
// Function:   Lint fixture: literal widths and an uncommented localparam.
// Golden:     model/demo.py::magic
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module magic (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    output logic [7:0] y
);
  localparam int unsigned LANES = 4;

  logic [7:0] a_q;

  always_ff @(posedge clk) begin
    if (!rst_n) a_q <= '0;
    else a_q <= a;
  end

  assign y = a_q + 8'(LANES);
endmodule
