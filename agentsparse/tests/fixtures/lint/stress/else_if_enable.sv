// Module:     else_if_enable
// Function:   Stress fixture: a register under `else if (en)`.
// Golden:     model/stress.py::else_if_enable
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module else_if_enable #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         en,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q;
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= '0;
    else if (en) x_q <= a;
  end
  assign y = x_q;
endmodule
