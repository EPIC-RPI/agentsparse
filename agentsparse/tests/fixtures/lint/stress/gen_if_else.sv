// Module:     gen_if_else
// Function:   Stress fixture: a generate if/else with named blocks.
// Golden:     model/stress.py::gen_if_else
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module gen_if_else #(
    parameter int W = 8,  // payload width
    parameter bit INV = 1'b0  // invert the output
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  if (INV) begin : g_inv
    assign y = ~a;
  end else begin : g_pass
    assign y = a;
  end
endmodule
