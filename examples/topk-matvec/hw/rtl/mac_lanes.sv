// Module:     mac_lanes
// Function:   N_OUT multiply-accumulate lanes: each cycle in_valid is high, lane i adds
//             in_x * (row i of the column word) to its accumulator. Products are
//             registered first, so the multiply and the add are separate pipeline stages.
// Golden:     model/topk_matvec.py::mac_columns
// Latency:    2 cycles: a column accepted in cycle t is in acc from cycle t+2
// Interfaces: in (in_valid, in_x, in_col), no handshake: one column per cycle;
//             clear (pulse) empties the accumulators; acc out, packed lane by lane
// Parameters: N_OUT, ACT_W, W_W, ACC_W

`include "params.svh"

module mac_lanes (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            clear,
    input  logic                            in_valid,
    input  logic signed [       `ACT_W-1:0] in_x,
    input  logic        [  `N_OUT*`W_W-1:0] in_col,
    output logic        [`N_OUT*`ACC_W-1:0] acc
);

  localparam int unsigned PROD_W = `ACT_W + `W_W;  // width of one signed product

  logic signed [PROD_W-1:0] prod_d[`N_OUT], prod_q[`N_OUT];  // stage 1: products
  logic signed [`ACC_W-1:0] acc_d[`N_OUT], acc_q[`N_OUT];  // stage 2: running sums
  logic prod_valid_d, prod_valid_q;

  always_comb begin
    prod_valid_d = in_valid;
    for (int i = 0; i < `N_OUT; i++) begin
      prod_d[i] = in_x * $signed(in_col[i*`W_W+:`W_W]);
      acc_d[i]  = acc_q[i];
      if (clear) acc_d[i] = '0;
      else if (prod_valid_q) acc_d[i] = acc_q[i] + `ACC_W'(prod_q[i]);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      prod_valid_q <= 1'b0;
      for (int i = 0; i < `N_OUT; i++) prod_q[i] <= '0;
      for (int i = 0; i < `N_OUT; i++) acc_q[i] <= '0;
    end else begin
      prod_valid_q <= prod_valid_d;
      for (int i = 0; i < `N_OUT; i++) prod_q[i] <= prod_d[i];
      for (int i = 0; i < `N_OUT; i++) acc_q[i] <= acc_d[i];
    end
  end

  always_comb begin
    for (int i = 0; i < `N_OUT; i++) acc[i*`ACC_W+:`ACC_W] = acc_q[i];
  end

endmodule
