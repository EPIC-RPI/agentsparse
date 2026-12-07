// Properties: op_wr_sr_gate (tests/test_operator_wr_sr_gate.py runs asp prove on them;
//             bound as live assertions in every kernel simulation with a writer and soft
//             reset)
//
// Outside a hold the gate is a wire, except that a beat reaches the adapter only once its
// burst was taken (the FIFO non-empty). On the adapter side a beat shown and not taken
// stays with its payload in every cycle, at a hold's start too. In a hold: the unit sees no ready; no request reaches
// the adapter except the one the unit was showing, untaken, on the last cycle before the
// hold, which stays with its payload until taken; while the gate holds a burst short of
// beats a beat is offered; a beat shown and not taken stays with its payload; a beat is
// the unit's own (the one it was showing, untaken, when the hold began) or a filler with
// no byte enabled and zero data (a filler's wlast stability and its count against the
// burst's length: the unit bench and fastsim); quiet means nothing owed (no request, no burst short of
// beats, every burst acknowledged). The burst FIFO never refuses a push. Assumed: the unit
// keeps its request and its beat stable while no hold intervenes (the stream contract,
// broken only by a reset); the adapter (op_wr_adapter) takes a beat only while a burst it
// took is short of beats, which is the gate's FIFO non-empty (the FIFO's counting of beats
// against each burst's length, and so wlast, is checked by the unit bench against the
// golden and by fastsim's memory, which fails on a WLAST that does not end its burst),
// takes a request only below WR_MAX_PEND pending and counts as pending at least every
// burst the gate still holds (it acknowledges a burst only after its last beat). Proven by
// k-induction on the word-level model (the 256-bit beat copies make bit-level pdr time
// out, as for op_wr_adapter); the a_inv_* assertions are the invariants the induction
// needs (the gate's copies equal the beat and request the unit showed).
// prove: engine=smtbmc depth=6

`include "mp_params.svh"
`include "op_wr_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_wr_sr_gate_props (
    input logic clk,
    input logic rst_n,
    input logic hold,
    input logic u_wr_valid,
    input logic u_wr_ready,
    input logic [`MP_ADDR_W-1:0] u_wr_addr,
    input logic [`MP_BEATS_W-1:0] u_wr_beats,
    input logic wr_valid,
    input logic wr_ready,
    input logic [`MP_ADDR_W-1:0] wr_addr,
    input logic [`MP_BEATS_W-1:0] wr_beats,
    input logic u_wr_dvalid,
    input logic u_wr_dready,
    input logic [`MP_BEAT_W-1:0] u_wr_data,
    input logic [`MP_BEAT_BYTES-1:0] u_wr_dstrb,
    input logic u_wr_dlast,
    input logic wr_dvalid,
    input logic wr_dready,
    input logic [`MP_BEAT_W-1:0] wr_data,
    input logic [`MP_BEAT_BYTES-1:0] wr_dstrb,
    input logic wr_dlast,
    input logic [`OP_WR_PEND_W-1:0] wr_pending,
    input logic quiet,
    // the gate's own state, by name (bind .*)
    input logic push_ready,
    input logic front_v,
    input logic [$clog2(`OP_WR_MAX_PEND+1)-1:0] count,
    input logic rq_q,
    input logic bt_q,
    input logic [`MP_ADDR_W-1:0] rq_addr_q,
    input logic [`MP_BEATS_W-1:0] rq_beats_q,
    input logic [`MP_BEAT_W-1:0] bt_data_q,
    input logic [`MP_BEAT_BYTES-1:0] bt_strb_q,
    input logic bt_last_q
);

  logic seen_q = 1'b0;  // a reset has passed
  logic live_q = 1'b0;  // the previous cycle was out of reset after one
  logic hold_q = 1'b0, u_stall_q = 1'b0, stall_q = 1'b0;
  logic ub_stall_q = 1'b0, b_stall_q = 1'b0;
  logic bt_prev_q = 1'b0;  // the gate's beat copy owed, the cycle before
  logic owed_rq_q = 1'b0;  // in a hold: the request shown before it is still owed
  logic owed_bt_q = 1'b0;  // in a hold: the beat shown before it is still untaken
  logic [`MP_ADDR_W-1:0] u_addr_q, addr_q, cp_addr_q;
  logic [`MP_BEATS_W-1:0] u_beats_q, beats_rq_q, cp_beats_q;
  logic [`MP_BEAT_W-1:0] u_data_q, data_q, cp_data_q;
  logic [`MP_BEAT_BYTES-1:0] u_strb_q, strb_q, cp_strb_q;
  logic u_last_q, last_q, cp_last_q;
  logic live, owed_rq, owed_bt, req_fire, beat_fire, cp_shown;

  assign live = rst_n && seen_q;
  assign req_fire = wr_valid && wr_ready;
  assign beat_fire = wr_dvalid && wr_dready;
  assign owed_rq = hold && (hold_q ? owed_rq_q : u_stall_q);
  assign owed_bt = hold && (hold_q ? owed_bt_q : ub_stall_q);
  // the beat on the adapter side is the one the unit showed last before the hold
  assign cp_shown = wr_data == cp_data_q && wr_dstrb == cp_strb_q && wr_dlast == cp_last_q;

  always_ff @(posedge clk) begin
    seen_q     <= seen_q || !rst_n;
    live_q     <= live;
    hold_q     <= hold;
    u_stall_q  <= rst_n && u_wr_valid && !wr_ready;
    stall_q    <= wr_valid && !wr_ready;
    ub_stall_q <= rst_n && u_wr_dvalid && !wr_dready;
    b_stall_q  <= wr_dvalid && !wr_dready;
    bt_prev_q  <= bt_q;
    owed_rq_q  <= rst_n && owed_rq && !req_fire;
    owed_bt_q  <= rst_n && owed_bt && !beat_fire;
    u_addr_q   <= u_wr_addr;
    u_beats_q  <= u_wr_beats;
    u_data_q   <= u_wr_data;
    u_strb_q   <= u_wr_dstrb;
    u_last_q   <= u_wr_dlast;
    addr_q     <= wr_addr;
    beats_rq_q <= wr_beats;
    data_q     <= wr_data;
    strb_q     <= wr_dstrb;
    last_q     <= wr_dlast;
    // the copies are reset as the gate's are: no assertion reads one before the unit has
    // shown a request (a beat) outside a hold since the reset, which overwrites it, and a
    // pre-reset value would otherwise survive in checker state
    if (!rst_n) begin
      cp_addr_q  <= '0;
      cp_beats_q <= '0;
    end else if (!hold && u_wr_valid) begin  // the request the unit shows, as the hold keeps it
      cp_addr_q  <= u_wr_addr;
      cp_beats_q <= u_wr_beats;
    end
    if (!rst_n) begin
      cp_data_q <= '0;
      cp_strb_q <= '0;
      cp_last_q <= 1'b0;
    end else if (!hold && u_wr_dvalid) begin  // the beat the unit shows, as the hold keeps it
      cp_data_q <= u_wr_data;
      cp_strb_q <= u_wr_dstrb;
      cp_last_q <= u_wr_dlast;
    end
  end

  always @(posedge clk) begin
    if (live && live_q && !hold && !hold_q && u_stall_q) begin  // the unit's own contract
      m_u_req_stable : assume (u_wr_valid && u_wr_addr == u_addr_q && u_wr_beats == u_beats_q);
    end
    if (live && live_q && !hold && !hold_q && ub_stall_q) begin
      m_u_beat_stable : assume (u_wr_dvalid && u_wr_data == u_data_q
                                && u_wr_dstrb == u_strb_q && u_wr_dlast == u_last_q);
    end
    if (live) begin  // the adapter's (op_wr_adapter.sv)
      m_beat_owed : assume (!wr_dready || front_v);
      m_pend_cap : assume (!wr_ready || int'(wr_pending) < `OP_WR_MAX_PEND);
      m_pend_counts : assume (int'(wr_pending) >= int'(count));
    end
    if (live && !hold) begin
      a_pass_req : assert (wr_valid == u_wr_valid && u_wr_ready == wr_ready
                           && (!u_wr_valid || (wr_addr == u_wr_addr && wr_beats == u_wr_beats)));
      a_pass_beat : assert (wr_dvalid == (u_wr_dvalid && front_v) && u_wr_dready == wr_dready
                            && (!u_wr_dvalid || (wr_data == u_wr_data
                                && wr_dstrb == u_wr_dstrb && wr_dlast == u_wr_dlast)));
    end
    if (live && hold) begin
      a_unit_cut : assert (!u_wr_ready && !u_wr_dready);
      a_no_new_request : assert (!wr_valid || (owed_rq && wr_addr == cp_addr_q
                                               && wr_beats == cp_beats_q));
      a_owed_request_shown : assert (!owed_rq || wr_valid);
      a_beat_offered_when_owed : assert (!front_v || wr_dvalid);
      a_beat_is_copy_or_filler : assert (!wr_dvalid || (owed_bt && cp_shown)
                                         || (wr_dstrb == '0 && wr_data == '0));
      a_quiet_means : assert (!quiet || (!wr_valid && !front_v && wr_pending == '0
                                         && !owed_rq));
    end
    if (live && live_q && hold && hold_q) begin  // the gate's copies are the unit's
      a_inv_owed_req : assert (rq_q == owed_rq_q);
      a_inv_beat_copy : assert (!bt_q || (owed_bt_q && bt_data_q == cp_data_q
                                          && bt_strb_q == cp_strb_q && bt_last_q == cp_last_q));
    end
    if (live && live_q) begin
      a_inv_req_copy : assert (!rq_q || (rq_addr_q == cp_addr_q && rq_beats_q == cp_beats_q));
    end
    if (live && live_q && !hold_q) begin  // out of a hold the beat copy follows the unit
      a_inv_copy_follows : assert (!bt_q || (bt_data_q == cp_data_q && bt_strb_q == cp_strb_q
                                             && bt_last_q == cp_last_q));
    end
    if (live && live_q && hold && hold_q && stall_q) begin  // the adapter side's contract
      a_req_stable : assert (wr_valid && wr_addr == addr_q && wr_beats == beats_rq_q);
    end
    if (live && live_q && hold && b_stall_q) begin  // (a filler's wlast: bench)
      a_beat_stable : assert (wr_dvalid && wr_data == data_q && wr_dstrb == strb_q
                              && (!bt_q || wr_dlast == last_q));
    end
    if (live && live_q && !hold && !hold_q && b_stall_q) begin  // passing: the unit's beat
      a_beat_stable_pass : assert (wr_dvalid && wr_data == data_q && wr_dstrb == strb_q
                                   && wr_dlast == last_q);
    end
    if (live && live_q && hold && hold_q && b_stall_q && (front_v || rq_q)) begin
      a_inv_stall : assert (bt_q ? (bt_prev_q && data_q == bt_data_q && strb_q == bt_strb_q
                                    && last_q == bt_last_q)
                                 : (!bt_prev_q && data_q == '0 && strb_q == '0));
    end
    if (live && live_q && !hold_q && b_stall_q) begin  // the beat shown before the hold
      a_inv_prev_beat : assert (data_q == cp_data_q && strb_q == cp_strb_q
                                && last_q == cp_last_q);
    end
    if (live) begin
      a_fifo_room : assert (!req_fire || push_ready);
      c_hold_req_owed : cover (hold && !hold_q && wr_valid && !wr_ready);
      c_hold_beat_owed : cover (hold && !hold_q && owed_bt && front_v);
      c_filler : cover (hold && beat_fire && wr_dstrb == '0);
      c_quiet : cover (hold && hold_q && quiet);
    end
  end

endmodule

bind op_wr_sr_gate op_wr_sr_gate_props u_props (.*);
/* verilator lint_on PROCASSINIT */
