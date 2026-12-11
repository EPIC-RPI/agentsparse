// Properties: spa_pfetch (asp prove spa_pfetch; live assertions in every simulation)
//
// The page and command streams keep the valid/ready contract; a command other than the end
// segment is never empty. The payload checked for stability is the command's kind, beats,
// planes and valid tokens and the page and tail counters it is formed from (the address is
// those times constants plus the frame's static bases: stable with them, spa_frames'
// register holds them). Assumed: a page has key and value planes (spa_check refuses zero
// bits); n_tail, sink and levels stable while a frame is issued; a frame starts when the
// last one is issued; cent_wait rises only with start (the frame's centroids are pending
// from its start on).
//
// Points (2026-11-24): the default point (16-bit descriptor counts) gave no
// verdict in 900 s (abc pdr), also with the payload narrowed to the counters; the same
// logic with 8-bit counts (N_W = 8: page_q and tok_q 9 bits, n_tail 8) is the proof (the
// counters are the only width N_W sets; the default point's bounded check of 40 cycles
// passed, record 45e47c).
// prove: N_W=8

module spa_pfetch_props #(
    parameter int unsigned P_PAGE_W = 1,
    parameter int unsigned P_NPK_W = 1,
    parameter int unsigned P_NPV_W = 1,
    parameter int unsigned P_END_W = 1,
    parameter int unsigned CMD_KIND_W = 1,
    parameter int unsigned CMD_BEATS_W = 1,
    parameter int unsigned CMD_NP_W = 1,
    parameter int unsigned CMD_NTOK_W = 1,
    parameter int unsigned FRAME_W = 1,
    parameter int unsigned CNT_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic p_valid,
    input logic p_ready,
    input logic [P_PAGE_W-1:0] p_page,
    input logic [P_NPK_W-1:0] p_npk,
    input logic [P_NPV_W-1:0] p_npv,
    input logic [P_END_W-1:0] p_end,
    input logic cmd_valid,
    input logic cmd_ready,
    input logic [CMD_KIND_W-1:0] cmd_kind,
    input logic [CMD_BEATS_W-1:0] cmd_beats,
    input logic [CMD_NP_W-1:0] cmd_np,
    input logic [CMD_NTOK_W-1:0] cmd_ntok,
    input logic start,
    input logic cent_wait,
    input logic busy,  // a frame is being issued (state not IDLE)
    input logic [FRAME_W-1:0] frame,
    input logic [CNT_W-1:0] counters  // page_q, tok_q
);

  localparam logic [CMD_KIND_W-1:0] K_END = CMD_KIND_W'(5);  // the end segment

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic cw_q = 1'b0;  // cent_wait in the cycle before
  /* verilator lint_on PROCASSINIT */
  logic [FRAME_W-1:0] frame_q;  // the fields in the cycle before

  always_ff @(posedge clk) begin
    seen_q  <= seen_q || !rst_n;
    cw_q    <= cent_wait;
    frame_q <= frame;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_planes : assume (!p_valid || p_end || (p_npk != '0 && p_npv != '0));
      m_idle_start : assume (!start || !busy);  // a frame starts when the last one is issued
      m_static : assume (!busy || frame == frame_q);
      m_cw : assume (!cent_wait || cw_q || start);
      a_not_empty : assert (!cmd_valid || cmd_kind == K_END || cmd_beats != '0);
    end
  end

  asp_stream_in_chk #(.W($bits({p_page, p_npk, p_npv, p_end}))) u_p_chk (
      .clk, .rst_n, .valid(p_valid), .ready(p_ready), .data({p_page, p_npk, p_npv, p_end})
  );
  asp_stream_out_chk #(.W($bits({cmd_kind, cmd_beats, cmd_np, cmd_ntok}) + CNT_W), .FAIR(2)) u_cmd_chk (
      .clk, .rst_n, .valid(cmd_valid), .ready(cmd_ready),
      .data({cmd_kind, cmd_beats, cmd_np, cmd_ntok, counters})
  );

endmodule

bind spa_pfetch spa_pfetch_props #(.P_PAGE_W($bits(p_page)), .P_NPK_W($bits(p_npk)), .P_NPV_W($bits(p_npv)), .P_END_W($bits(p_end)), .CMD_KIND_W($bits(cmd_kind)), .CMD_BEATS_W($bits(cmd_beats)), .CMD_NP_W($bits(cmd_np)), .CMD_NTOK_W($bits(cmd_ntok)), .FRAME_W($bits({n_tail, sink, levels})), .CNT_W($bits({page_q, tok_q}))) u_props (.*, .busy(state_q != IDLE), .frame({n_tail, sink, levels}), .counters({page_q, tok_q}));
