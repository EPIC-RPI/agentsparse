// Properties: spa_rank (asp prove spa_rank; live assertions in every simulation)
// prove:      N_CAND_MAX=8
//
// The page stream keeps the valid/ready contract; the thresholds the scan uses change only
// when it latches the frame's (thr_ok, at the scan's start).

module spa_rank_props #(
    parameter int unsigned P_PAGE_W = 1,
    parameter int unsigned P_NPK_W = 1,
    parameter int unsigned P_NPV_W = 1,
    parameter int unsigned P_END_W = 1,
    parameter int unsigned THR_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic p_valid,
    input logic p_ready,
    input logic [P_PAGE_W-1:0] p_page,
    input logic [P_NPK_W-1:0] p_npk,
    input logic [P_NPV_W-1:0] p_npv,
    input logic [P_END_W-1:0] p_end,
    input logic [THR_W-1:0] thr_q,  // the latched thresholds (mode, thr, take)
    input logic [THR_W-1:0] thr_d,
    input logic thr_ok
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end

  // the scan's thresholds move only in a cycle with thr_ok (the latch)
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      a_latch_ok : assert (thr_d == thr_q || thr_ok);
    end
  end

  asp_stream_out_chk #(.W($bits({p_page, p_npk, p_npv, p_end})), .FAIR(2)) u_p_chk (
      .clk, .rst_n, .valid(p_valid), .ready(p_ready), .data({p_page, p_npk, p_npv, p_end})
  );

endmodule

bind spa_rank spa_rank_props #(.THR_W($bits({mode_q, thr_q, take_q})), .P_PAGE_W($bits(p_page)), .P_NPK_W($bits(p_npk)), .P_NPV_W($bits(p_npv)), .P_END_W($bits(p_end))) u_props (.*, .thr_q({mode_q, thr_q, take_q}), .thr_d({mode_d, thr_d, take_d}));
