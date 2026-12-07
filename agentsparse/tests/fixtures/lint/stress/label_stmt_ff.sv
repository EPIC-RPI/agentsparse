// Module:     label_stmt_ff
// Function:   Stress fixture: a statement label on a register assignment.
// Golden:     model/stress.py::label_stmt_ff
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module label_stmt_ff #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q, x_d;
  assign x_d = a;
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= '0;
    else begin
      l_upd : x_q <= x_d;
    end
  end
  assign y = x_q;
endmodule
