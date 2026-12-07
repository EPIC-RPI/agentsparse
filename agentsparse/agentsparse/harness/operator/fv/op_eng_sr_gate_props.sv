// Properties: op_eng_sr_gate (tests/test_operator_gate_proof.py runs asp prove on them)
//
// Outside a hold the gate is a wire. In a hold: no request reaches the adapter except the
// one the engine was showing, untaken, on the last cycle before the hold, which stays on
// the bus with its payload until taken (the adapter side keeps the stream contract); the
// engine sees no response and every response is taken; quiet means nothing pending, no
// burst outstanding, no AR and no response offered. Assumed: the engine keeps its own
// request stable while no hold intervenes (the stream contract, broken only by a reset).

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_eng_sr_gate_props (
    input logic clk,
    input logic rst_n,
    input logic hold,
    input logic u_req_valid,
    input logic u_req_ready,
    input logic [`MP_ADDR_W-1:0] u_req_addr,
    input logic [`MP_BEATS_W-1:0] u_req_beats,
    input logic [`MP_TAG_W-1:0] u_req_tag,
    input logic req_valid,
    input logic req_ready,
    input logic [`MP_ADDR_W-1:0] req_addr,
    input logic [`MP_BEATS_W-1:0] req_beats,
    input logic [`MP_TAG_W-1:0] req_tag,
    input logic rsp_valid,
    input logic rsp_ready,
    input logic u_rsp_valid,
    input logic u_rsp_ready,
    input logic [`MP_OCC_W-1:0] occupancy,
    input logic arvalid,
    input logic quiet
);

  logic seen_q = 1'b0;  // a reset has passed
  logic live_q = 1'b0;  // the previous cycle was out of reset after one
  logic hold_q = 1'b0, u_stall_q = 1'b0, stall_q = 1'b0;
  logic owed_q = 1'b0;  // in a hold: the request shown before it is still owed
  logic [`MP_ADDR_W-1:0] u_addr_q, addr_q;
  logic [`MP_BEATS_W-1:0] u_beats_q, beats_q;
  logic [`MP_TAG_W-1:0] u_tag_q, tag_q;
  logic live, owed_d;

  assign live = rst_n && seen_q;
  // owed: shown untaken in the last cycle before the hold, and not taken since
  assign owed_d = hold ? ((hold_q ? owed_q : u_stall_q) && !(req_valid && req_ready)) : 1'b0;

  always_ff @(posedge clk) begin
    seen_q    <= seen_q || !rst_n;
    live_q    <= live;
    hold_q    <= hold;
    u_stall_q <= rst_n && u_req_valid && !req_ready;
    stall_q   <= req_valid && !req_ready;
    owed_q    <= rst_n && owed_d;
    u_addr_q  <= u_req_addr;
    u_beats_q <= u_req_beats;
    u_tag_q   <= u_req_tag;
    addr_q    <= req_addr;
    beats_q   <= req_beats;
    tag_q     <= req_tag;
  end

  always @(posedge clk) begin
    if (live && live_q && !hold && !hold_q && u_stall_q) begin  // the engine's own contract
      m_u_req_stable : assume (u_req_valid && u_req_addr == u_addr_q
                               && u_req_beats == u_beats_q && u_req_tag == u_tag_q);
    end
    if (live && !hold) begin
      a_pass_req : assert (req_valid == u_req_valid && u_req_ready == req_ready
                           && (!u_req_valid || (req_addr == u_req_addr
                               && req_beats == u_req_beats && req_tag == u_req_tag)));
      a_pass_rsp : assert (u_rsp_valid == rsp_valid && rsp_ready == u_rsp_ready);
    end
    if (live && hold) begin
      a_no_new_request : assert (!req_valid || (hold_q ? owed_q : u_stall_q));
      a_engine_cut : assert (!u_req_ready && !u_rsp_valid && rsp_ready);
    end
    if (live && live_q && hold && stall_q) begin  // the adapter side keeps the contract
      a_req_stable : assert (req_valid && req_addr == addr_q && req_beats == beats_q
                             && req_tag == tag_q);
    end
    if (live && hold && hold_q && owed_q) begin
      a_owed_shown : assert (req_valid);
    end
    if (live && hold && (hold_q ? owed_q : u_stall_q)) begin
      a_owed_not_quiet : assert (!quiet);
    end
    if (live) begin
      a_quiet_means : assert (!quiet || (occupancy == '0 && !arvalid && !rsp_valid));
      c_hold_pending : cover (hold && !hold_q && req_valid && !req_ready);
      c_hold_drop : cover (hold && rsp_valid);
      c_quiet : cover (hold && quiet);
    end
  end

endmodule

bind op_eng_sr_gate op_eng_sr_gate_props u_props (.*);
/* verilator lint_on PROCASSINIT */
