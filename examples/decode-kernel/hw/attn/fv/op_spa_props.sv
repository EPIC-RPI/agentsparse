// Properties: op_spa (live assertions in every simulation; a review, 2026-11-25)
// prove: timeout=300 depth=12
//
// Two hand-over facts of two frames in flight that held by argument only:
//  a_back_empty: when a frame enters the back stage (k_start) nothing of the previous back
//    frame is left in it: no key or value beat after the value buffer or the splitters, no
//    key or value token, logit, weight or accumulator row valid, and no entry of the
//    logit buffer open (spa_smax_ybuf). It rests on "the last output beat is the last thing
//    a frame does".
//  a_latch_first: spa_bounds starts the next frame's selection (it rewrites the thresholds)
//    only when spa_rank is not in BOUND (the cycle it copies them), unless the frame in
//    BOUND is the one still held by the front (one frame in both registers: its own
//    selection). Before, this was a count of spa_front's states.
// Bounded, not proven: the cone is the whole engine; on 2026-11-25 (framework 76cee64) bmc
// passed 12 cycles and pdr gave no verdict in 300 s (the budget above keeps the regression
// short). The two lines run live in every simulation: the unit bench and fastsim.

module op_spa_props (
    input logic       clk,
    input logic       rst_n,
    input logic       k_start,
    input logic       vb_valid,
    input logic       ks_valid,
    input logic       vs_valid,
    input logic       kt_valid,
    input logic       vt_valid,
    input logic       y_valid,
    input logic       w_valid,
    input logic       r_valid,
    input logic [1:0] ybuf_open,
    input logic       b_start,
    input logic [2:0] rank_state,
    input logic       f_held,
    input logic       handed
);

  localparam logic [2:0] R_BOUND = 3'd1;  // spa_rank's state_e: IDLE, BOUND, ...

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */
  always_ff @(posedge clk) seen_q <= seen_q || !rst_n;

  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      a_back_empty : assert (!k_start || !(vb_valid || ks_valid || vs_valid || kt_valid
                                           || vt_valid || y_valid || w_valid || r_valid
                                           || ybuf_open != '0));
      a_latch_first : assert (!(b_start && rank_state == R_BOUND) || (f_held && handed));
      c_kstart : cover (k_start);
      c_bstart : cover (b_start);
    end
  end

endmodule

bind op_spa op_spa_props u_props (
    .clk,
    .rst_n,
    .k_start,
    .vb_valid,
    .ks_valid,
    .vs_valid,
    .kt_valid,
    .vt_valid,
    .y_valid,
    .w_valid,
    .r_valid,
    .ybuf_open (u_smax.u_ybuf.open_q),
    .b_start   (u_scores.b_start),
    .rank_state(u_rank.state_q),
    .f_held,
    .handed    (u_frames.handed_q)
);
