// Properties: spa_cent (asp prove spa_cent; live assertions in every simulation)
// prove:      G_MAX=1
//
// The centroid and score streams keep the valid/ready contract. Assumed: no beat in the clear cycle.

module spa_cent_props #(
    parameter int unsigned C_DATA_W = 1,
    parameter int unsigned S_SCORE_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic clear,
    input logic c_valid,
    input logic c_ready,
    input logic [C_DATA_W-1:0] c_data,
    input logic s_valid,
    input logic s_ready,
    input logic [S_SCORE_W-1:0] s_score
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin  // sampled at the edge, as the module samples its inputs
    if (seen_q && rst_n) begin
      m_no_beat_in_clear : assume (!(clear && c_valid));
    end
  end

  asp_stream_in_chk #(.W($bits({c_data}))) u_c_chk (
      .clk, .rst_n, .valid(c_valid), .ready(c_ready), .data({c_data})
  );
  asp_stream_out_chk #(.W($bits({s_score})), .FAIR(2)) u_s_chk (
      .clk, .rst_n, .valid(s_valid), .ready(s_ready), .data({s_score})
  );

endmodule

bind spa_cent spa_cent_props #(.C_DATA_W($bits(c_data)), .S_SCORE_W($bits(s_score))) u_props (.*);
