// Module:     hier_ref
// Function:   Stress fixture: a register fed by a signal inside a generate scope.
// Golden:     model/stress.py::hier_ref
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module hier_ref #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q;
  if (1) begin : g_src
    logic [W-1:0] v;
    assign v = ~a;
  end
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= '0;
    else x_q <= g_src.v;
  end
  assign y = x_q;
endmodule
