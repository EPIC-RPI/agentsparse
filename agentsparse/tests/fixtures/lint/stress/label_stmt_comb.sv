// Module:     label_stmt_comb
// Function:   Stress fixture: a statement label on an assignment in always_comb.
// Golden:     model/stress.py::label_stmt_comb
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module label_stmt_comb #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         en,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q, x_d;
  always_comb begin
    x_d = x_q;
    if (en) begin
      l_set : x_d = a;
    end
  end
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= '0;
    else x_q <= x_d;
  end
  assign y = x_q;
endmodule
