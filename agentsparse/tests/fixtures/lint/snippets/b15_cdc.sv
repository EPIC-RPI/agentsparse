// Module:     b15_cdc
// Function:   Flag raised in clk domain, read in clk_b domain.
// Golden:     model/snip.py::b15_cdc
// Latency:    1 cycle
// Interfaces: a [level]: a; y [level]: y
// Parameters: none

module b15_cdc (
    input  logic clk,
    input  logic clk_b,
    input  logic rst_n,
    input  logic a,
    output logic y
);

  logic f_d, f_q;  // flag, clk domain
  logic g_d, g_q;  // copy, clk_b domain

  assign f_d = a;
  assign g_d = f_q;

  always_ff @(posedge clk) begin
    if (!rst_n) f_q <= 1'b0;
    else f_q <= f_d;
  end

  always_ff @(posedge clk_b) begin
    if (!rst_n) g_q <= 1'b0;
    else g_q <= g_d;
  end

  assign y = g_q;

endmodule
