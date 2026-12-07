// Module:     macro_expr
// Function:   Stress fixture: a function-like macro in an expression and in an always_ff right-hand side.
// Golden:     model/stress.py::macro_expr
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

`define STRESS_MAX(p, q) ((p) > (q) ? (p) : (q))

module macro_expr #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q, x_d, z_q;
  always_comb x_d = `STRESS_MAX(a, b);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      x_q <= '0;
      z_q <= '0;
    end else begin
      x_q <= x_d;
      z_q <= `STRESS_MAX(x_q, a);
    end
  end
  assign y = x_q ^ z_q;
endmodule
