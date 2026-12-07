// Module:     ifdef_ff_header
// Function:   Stress fixture: an ifdef around an always_ff header (the formatter pitfall).
// Golden:     model/stress.py::ifdef_ff_header
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module ifdef_ff_header #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q, x_d;
  assign x_d = a;
`ifdef ASYNC_RESET
  always_ff @(posedge clk or negedge rst_n) begin
`else
  always_ff @(posedge clk) begin
`endif
    if (!rst_n) x_q <= '0;
    else x_q <= x_d;
  end
  assign y = x_q;
endmodule
