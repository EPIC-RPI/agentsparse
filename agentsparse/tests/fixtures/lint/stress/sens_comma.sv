// Module:     sens_comma
// Function:   Stress fixture: a comma-separated sensitivity list with an asynchronous reset.
// Golden:     model/stress.py::sens_comma
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module sens_comma #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q;
  always_ff @(posedge clk, negedge rst_n) begin
    if (!rst_n) x_q <= '0;
    else x_q <= a;
  end
  assign y = x_q;
endmodule
