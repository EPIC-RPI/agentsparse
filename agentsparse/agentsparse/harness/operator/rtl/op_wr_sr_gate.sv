// Module:     op_wr_sr_gate
// Function:   Keeps a unit's write port legal while a soft reset holds the unit in reset:
//             the request and the beat it was showing are kept until taken, every burst
//             the adapter took is completed with fillers that enable no byte, and quiet
//             reports nothing owed; outside a hold it passes the port through, a beat
//             only once its burst was taken (so a hold never withdraws one).
// Golden:     model/soft_reset.py::wr_gate
// Latency:    combinational outside a hold; quiet 1 cycle after the last owed beat, or in
//             the cycle wr_pending reaches 0
// Interfaces: hold [level]: hold (the unit's reset, op_soft_reset's unit_rst_n low);
//             u_wr [stream]: u_wr_valid, u_wr_ready, u_wr_addr, u_wr_beats (unit side);
//             wr [stream]: wr_valid, wr_ready, wr_addr, wr_beats (op_wr_adapter side);
//             u_wd [stream]: u_wr_dvalid, u_wr_dready, u_wr_data, u_wr_dstrb, u_wr_dlast;
//             wd [stream]: wr_dvalid, wr_dready, wr_data, wr_dstrb, wr_dlast (adapter);
//             pending [level]: wr_pending (the adapter's bursts not yet acknowledged);
//             quiet [level]: quiet
// Parameters: ADDR_W, BEATS_W, BEAT_W, BEAT_BYTES, WR_PEND_W, WR_MAX_PEND
//
// In a hold: a request the unit was showing, untaken, when the hold began is presented to
// the adapter (from a copy) until taken, no other request passes; a beat the unit was
// showing, untaken, is presented (from a copy) until taken; each beat the unit no longer
// gives is a filler (data 0, strobe 0: no byte written) with wr_dlast on its burst's last
// beat by count; quiet: no request or beat owed, no burst short of beats, wr_pending 0.
// The burst counts come from the adapter's side of the request port, so they are the
// AWLEN + 1 of the bursts on the AXI channel; op_wr_adapter passes a beat only after its
// burst's AW was taken, which is at least one cycle after the request (a burst's count is
// in the FIFO before its first beat can pass). A burst is popped on its last beat by count.
// A beat shown with no burst taken or requested for it was never on the AXI channel and
// is dropped in a hold. The copies are taken every cycle the unit shows a request or a beat
// (the unit keeps both stable until taken: the stream contract, broken only by its reset).
// The FIFO never fills: it holds at most the adapter's pending bursts (WR_MAX_PEND).
`include "mp_params.svh"
`include "op_wr_params.svh"

module op_wr_sr_gate (
    input logic clk,
    input logic rst_n,

    input logic hold,

    input  logic                   u_wr_valid,
    output logic                   u_wr_ready,
    input  logic [ `MP_ADDR_W-1:0] u_wr_addr,
    input  logic [`MP_BEATS_W-1:0] u_wr_beats,
    output logic                   wr_valid,
    input  logic                   wr_ready,
    output logic [ `MP_ADDR_W-1:0] wr_addr,
    output logic [`MP_BEATS_W-1:0] wr_beats,

    input  logic                      u_wr_dvalid,
    output logic                      u_wr_dready,
    input  logic [    `MP_BEAT_W-1:0] u_wr_data,
    input  logic [`MP_BEAT_BYTES-1:0] u_wr_dstrb,
    input  logic                      u_wr_dlast,
    output logic                      wr_dvalid,
    input  logic                      wr_dready,
    output logic [    `MP_BEAT_W-1:0] wr_data,
    output logic [`MP_BEAT_BYTES-1:0] wr_dstrb,
    output logic                      wr_dlast,

    input  logic [`OP_WR_PEND_W-1:0] wr_pending,
    output logic                     quiet
);

  localparam int unsigned DEPTH = `OP_WR_MAX_PEND;  // bursts the adapter keeps pending
  localparam int unsigned CNT_W = $clog2(DEPTH + 1);

  logic rq_q, rq_d, bt_q, bt_d;  // a request / a beat shown and owed in the hold
  logic [`MP_ADDR_W-1:0] rq_addr_q, rq_addr_d;  // the request, copied while shown
  logic [`MP_BEATS_W-1:0] rq_beats_q, rq_beats_d;
  logic [`MP_BEAT_W-1:0] bt_data_q, bt_data_d;  // the beat, copied while shown
  logic [`MP_BEAT_BYTES-1:0] bt_strb_q, bt_strb_d;
  logic bt_last_q, bt_last_d;
  logic [`MP_BEATS_W-1:0] sent_q, sent_d;  // beats given of the front burst
  logic [`MP_BEATS_W-1:0] front;  // the front burst's beats
  logic front_v, req_fire, beat_fire, last_beat, push_ready;
  logic [CNT_W-1:0] count;

  assign req_fire  = wr_valid && wr_ready;
  assign beat_fire = wr_dvalid && wr_dready && front_v;
  assign last_beat = sent_q + 1'b1 == front;

  asp_fifo #(
      .WIDTH(`MP_BEATS_W),
      .DEPTH(DEPTH)
  ) u_bursts (  // the beats of each burst the adapter took, until its last beat
      .clk,
      .rst_n,
      .push_valid(req_fire),
      .push_ready,
      .push_data (wr_beats),
      .pop_valid (front_v),
      .pop_ready (beat_fire && last_beat),
      .pop_data  (front),
      .count
  );

  assign wr_valid    = hold ? rq_q : u_wr_valid;
  assign wr_addr     = hold ? rq_addr_q : u_wr_addr;
  assign wr_beats    = hold ? rq_beats_q : u_wr_beats;
  assign u_wr_ready  = wr_ready && !hold;
  assign wr_dvalid   = front_v && (hold || u_wr_dvalid);  // a beat only for a taken burst
  assign wr_data     = hold ? (bt_q ? bt_data_q : '0) : u_wr_data;
  assign wr_dstrb    = hold ? (bt_q ? bt_strb_q : '0) : u_wr_dstrb;  // a filler: no byte
  assign wr_dlast    = hold ? (bt_q ? bt_last_q : last_beat) : u_wr_dlast;
  assign u_wr_dready = wr_dready && !hold;
  assign quiet       = !rq_q && !bt_q && !front_v && wr_pending == '0;

  always_comb begin
    rq_d       = hold ? (rq_q && !wr_ready) : (u_wr_valid && !wr_ready);
    bt_d       = hold ? (bt_q && !wr_dready && (front_v || rq_q)) : (u_wr_dvalid && !wr_dready);
    rq_addr_d  = (!hold && u_wr_valid) ? u_wr_addr : rq_addr_q;
    rq_beats_d = (!hold && u_wr_valid) ? u_wr_beats : rq_beats_q;
    bt_data_d  = (!hold && u_wr_dvalid) ? u_wr_data : bt_data_q;
    bt_strb_d  = (!hold && u_wr_dvalid) ? u_wr_dstrb : bt_strb_q;
    bt_last_d  = (!hold && u_wr_dvalid) ? u_wr_dlast : bt_last_q;
    sent_d     = beat_fire ? (last_beat ? '0 : sent_q + 1'b1) : sent_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rq_q       <= 1'b0;
      bt_q       <= 1'b0;
      rq_addr_q  <= '0;
      rq_beats_q <= '0;
      bt_data_q  <= '0;
      bt_strb_q  <= '0;
      bt_last_q  <= 1'b0;
      sent_q     <= '0;
    end else begin
      rq_q       <= rq_d;
      bt_q       <= bt_d;
      rq_addr_q  <= rq_addr_d;
      rq_beats_q <= rq_beats_d;
      bt_data_q  <= bt_data_d;
      bt_strb_q  <= bt_strb_d;
      bt_last_q  <= bt_last_d;
      sent_q     <= sent_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, push_ready, count};

endmodule : op_wr_sr_gate
