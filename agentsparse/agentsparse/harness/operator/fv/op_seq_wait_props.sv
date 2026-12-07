// Properties: op_seq_wait (asp prove --harness operator op_seq_wait)
// prove:      depth=20
// prove:      CNT_W=8
//
// The waiter keeps the valid/ready contract on its bus request, has one request in flight
// at a time and none outside a wait; it reads only STATUS and RESULT and writes only
// SOFT_RESET, and that only after an abort or once the watchdog's 2^k cycles have passed
// (proven with an 8-bit watchdog counter, CNT_W=8); it answers each init or go exactly once; and
// a call it reports as done without error was checked as the host checks it: its RESULT
// was read and equal to the expected bytes given at go (the record register moves on to
// the next record while the call runs), and the STATUS before showed FEED_IDLE. A
// watchdog halt needs a watchdog. The step's side is assumed (one init or go at a time),
// and the bus answers only a request it was given.

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_wait_chk (
    input logic                       clk,
    input logic                       rst_n,
    input logic                       init,
    input logic                       go,
    input logic                       abort_pend,
    input logic [`MP_AXIL_DATA_W-1:0] expected,
    input logic [                5:0] watchdog,
    input logic                       done_valid,
    input logic [                3:0] done_err,
    input logic                       wt_valid,
    input logic                       wt_ready,
    input logic                       wt_write,
    input logic [`MP_AXIL_ADDR_W-1:0] wt_addr,
    input logic                       rsp_valid,
    input logic                       rsp_owner,
    input logic [`MP_AXIL_DATA_W-1:0] rsp_rdata,
    input logic                       rsp_err
);
  localparam logic [`MP_AXIL_ADDR_W-1:0] STATUS = 'h004, RESULT = 'h010, SOFT_RESET = 'h018;
  localparam int unsigned FEED_IDLE = 3;  // STATUS bit (model/csr.py)
  logic seen_q = 1'b0;  // a reset has passed
  logic act_q = 1'b0;  // an init or a go not yet answered
  logic init_q = 1'b0;  // ... and it is an init
  logic pend_q = 1'b0;  // a request taken, its response not yet given
  logic ab_q = 1'b0;  // abort_pend was high during this wait
  logic res_ok_q = 1'b0;  // RESULT was read in this wait and equal to the expected bytes
  logic feed_q = 1'b0;  // the last STATUS read in this wait showed FEED_IDLE
  logic wd_q = 1'b0;  // this wait has a watchdog
  logic [5:0] wdl_q = '0;  // its log2 cycles
  logic [8:0] cyc_q = '0;  // cycles since go (saturating)
  logic [`MP_AXIL_DATA_W-1:0] exp_q = '0;  // the expected bytes given at go
  logic [`MP_AXIL_ADDR_W-1:0] req_q = '0;  // the register of the request in flight
  logic live, mine;
  assign live = rst_n && seen_q;
  assign mine = rsp_valid && rsp_owner;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) {act_q, init_q, pend_q, ab_q, res_ok_q, feed_q} <= '0;
    else begin
      if (init || go) begin
        {act_q, init_q, ab_q, res_ok_q, feed_q, wd_q} <= {2'b10 | 2'(init), 3'b000, watchdog != '0};
        exp_q <= expected;
        {wdl_q, cyc_q} <= {watchdog, 9'd0};
      end else if (act_q && cyc_q != '1) cyc_q <= cyc_q + 9'd1;
      if (done_valid) act_q <= 1'b0;
      if (abort_pend && act_q) ab_q <= 1'b1;
      if (wt_valid && wt_ready) {pend_q, req_q} <= {1'b1, wt_addr};
      if (mine) begin
        pend_q <= 1'b0;
        if (req_q == RESULT) res_ok_q <= !rsp_err && rsp_rdata == exp_q;
        if (req_q == STATUS) feed_q <= rsp_rdata[FEED_IDLE];
      end
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_one_at_a_time : assume (!(init || go) || (!act_q && !(init && go)));
      m_answer_given : assume (!mine || pend_q);
      a_one_request : assert (!(wt_valid && pend_q));
      a_quiet_outside : assert (!wt_valid || act_q);
      a_registers : assert (!wt_valid || (wt_write ? wt_addr == SOFT_RESET
                                          : (wt_addr == STATUS || wt_addr == RESULT)));
      a_reset_on_abort : assert (!(wt_valid && wt_write) || ab_q
                                 || (wd_q && 32'(cyc_q) >= (32'd1 << (wdl_q > 6'd7 ? 6'd7 : wdl_q))));
      a_answer_once : assert (!done_valid || act_q);
      a_checked : assert (!(done_valid && done_err == '0 && !init_q) || (res_ok_q && feed_q));
      a_watchdog_set : assert (!(done_valid && done_err == 4'd7) || wd_q);
      c_done : cover (done_valid && done_err == '0 && !init_q);
      c_abort : cover (done_valid && done_err == 4'd10);
      c_result : cover (done_valid && done_err == 4'd5);
    end
  end
endmodule

bind op_seq_wait asp_stream_out_chk #(.W(1 + `MP_AXIL_ADDR_W + `MP_AXIL_DATA_W)) u_wt_chk (.clk, .rst_n, .valid(wt_valid), .ready(wt_ready), .data({wt_write, wt_addr, wt_wdata}));
bind op_seq_wait op_seq_wait_chk u_chk (.clk, .rst_n, .init, .go, .abort_pend, .expected, .watchdog, .done_valid, .done_err, .wt_valid, .wt_ready, .wt_write, .wt_addr, .rsp_valid, .rsp_owner, .rsp_rdata, .rsp_err);
