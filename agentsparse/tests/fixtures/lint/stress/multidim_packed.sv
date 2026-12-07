// Module:     multidim_packed
// Function:   Stress fixture: a two-dimensional packed array, sliced per lane.
// Golden:     model/stress.py::multidim_packed
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module multidim_packed #(
    parameter int W = 8,  // payload width
    parameter int N = 4  // lanes
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic [N-1:0][W-1:0] in_data,
    output logic [N-1:0][W-1:0] out_data,
    output logic [N-1:0]        out_top
);
  logic [N-1:0][W-1:0] v_q, v_d;

  always_comb begin
    v_d = v_q;
    for (int i = 0; i < N; i++) begin
      v_d[i] = v_q[i] + in_data[i];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) v_q <= '0;
    else v_q <= v_d;
  end

  always_comb begin
    for (int i = 0; i < N; i++) out_top[i] = v_q[i][W-1];
  end
  assign out_data = v_q;
endmodule
