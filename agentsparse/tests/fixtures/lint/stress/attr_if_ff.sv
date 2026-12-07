// Module:     attr_if_ff
// Function:   Stress fixture: an attribute on the reset if of an always_ff.
// Golden:     model/stress.py::attr_if_ff
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module attr_if_ff #(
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
    (* full_case *)
    if (!rst_n) x_q <= '0;
    else x_q <= x_d;
  end
  assign y = x_q;
endmodule
