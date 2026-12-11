// Properties: spa_scores (asp prove spa_scores; live assertions in every simulation)
// prove:      N_CAND_MAX=8
//
// The score stream keeps the valid/ready contract; done pulses once per ranked start,
// after the last score was stored; nothing is stored when no ranked frame collects.

module spa_scores_props #(
    parameter int unsigned S_SCORE_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic ranked,
    input logic done,
    input logic store,
    input logic s_valid,
    input logic s_ready,
    input logic [S_SCORE_W-1:0] s_score
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic open_q = 1'b0;  // a ranked start without its done yet
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) open_q <= 1'b0;
    else if (start && ranked && !open_q) open_q <= 1'b1;
    else if (done) open_q <= 1'b0;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_one : assume (!(start && open_q));  // the next frame starts after this one's done
      a_done : assert (!done || open_q);
      a_store : assert (!store || open_q);
    end
  end

  asp_stream_in_chk #(.W($bits({s_score}))) u_s_chk (
      .clk, .rst_n, .valid(s_valid), .ready(s_ready), .data({s_score})
  );

endmodule

bind spa_scores spa_scores_props #(.S_SCORE_W($bits(s_score))) u_props (.*);
