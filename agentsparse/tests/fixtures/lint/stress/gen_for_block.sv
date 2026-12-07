// Module:     gen_for_block
// Function:   Stress fixture: a generate loop with a named block holding its own registers.
// Golden:     model/stress.py::gen_for_block
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module gen_for_block #(
    parameter int W = 8,  // payload width
    parameter int N = 4  // lanes
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic [N-1:0][W-1:0] in_data,
    output logic [N-1:0][W-1:0] out_data
);
  for (genvar g = 0; g < N; g++) begin : g_lane
    logic [W-1:0] x_q, x_d;
    always_comb x_d = in_data[g] + W'(g);
    always_ff @(posedge clk) begin
      if (!rst_n) x_q <= '0;
      else x_q <= x_d;
    end
    assign out_data[g] = x_q;
  end
endmodule
