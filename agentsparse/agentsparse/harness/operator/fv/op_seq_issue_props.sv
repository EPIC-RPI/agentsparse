// Properties: op_seq_issue (asp prove --harness operator op_seq_issue)
// prove:      depth=16
//
// The issue keeps the valid/ready contract on its bus request, has one request in flight
// and none outside a go; it answers each go exactly once; a CALL's START is offered only
// once no queued word is left, and a word is marked written only on its own response; a
// WRITE record is one transaction and no START, and only a WRITE makes the shadow forget;
// a WRITE to a protected word (CTRL, SOFT_RESET, the sequencer's window) is never offered
// to the bus, is answered once with ERR_PROT and leaves the shadow as it was.
// The step's side is assumed (one go at a time), the bus answers only a request it was
// given, and the shadow's first queued word holds still until it is written.

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_issue_chk (
    input logic                       clk,
    input logic                       rst_n,
    input logic                       go,
    input logic [              255:0] rec,
    input logic                       is_write,
    input logic                       pending,
    input logic [`MP_AXIL_ADDR_W-1:0] rd_off,
    input logic [               31:0] rd_val,
    input logic                       taken,
    input logic                       forget,
    input logic                       done_valid,
    input logic [                3:0] done_err,
    input logic                       started,
    input logic                       ex_valid,
    input logic                       ex_ready,
    input logic [`MP_AXIL_ADDR_W-1:0] ex_addr,
    input logic                       rsp_valid,
    input logic                       rsp_owner
);
  logic seen_q = 1'b0;  // a reset has passed
  logic act_q = 1'b0;  // a go not yet answered
  logic wr_q = 1'b0;  // ... for a WRITE record
  logic pend_q = 1'b0;  // a request taken, its response not yet given
  logic [1:0] n_q = '0;  // transactions taken in this go (saturating)
  logic taken_q = 1'b0;  // a word was marked written last cycle
  logic [`MP_AXIL_ADDR_W+31:0] first_q = '0;  // the first queued word last cycle
  logic pend_prev_q = 1'b0;  // a word was queued last cycle
  logic [255:0] rec_q = '0;  // the record at go
  logic live, mine, prot_q;
  logic [`MP_AXIL_ADDR_W-1:0] a_q;
  assign live = rst_n && seen_q;
  assign mine = rsp_valid && !rsp_owner;
  assign a_q = rec_q[32+:`MP_AXIL_ADDR_W];  // the WRITE's offset as the bus sees it
  assign prot_q = a_q[`MP_AXIL_ADDR_W-1:2] == '0 || a_q[`MP_AXIL_ADDR_W-1:2] == 'h6
               || (a_q >= 'hE00 && a_q < 'hF00);
  always_ff @(posedge clk) begin
    seen_q  <= seen_q || !rst_n;
    taken_q <= taken;
    first_q <= {rd_off, rd_val};
    pend_prev_q <= pending;
    if (!rst_n) {act_q, wr_q, pend_q, n_q} <= '0;
    else begin
      if (go) {act_q, wr_q, n_q, rec_q} <= {1'b1, is_write, 2'd0, rec};
      if (done_valid) act_q <= 1'b0;
      if (ex_valid && ex_ready) begin
        pend_q <= 1'b1;
        if (n_q != 2'd3) n_q <= n_q + 2'd1;
      end
      if (mine) pend_q <= 1'b0;
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_one_go : assume (!go || !act_q);
      m_record_held : assume (!act_q || go || rec == rec_q);  // the record register holds
      m_answer_given : assume (!mine || pend_q);
      m_first_holds : assume (!act_q || taken_q || {rd_off, rd_val} == first_q);
      m_pending_holds : assume (!act_q || taken_q || !(pend_prev_q && !pending));
      m_offsets : assume (rd_off >= 'h020);  // configuration words: UNIT_SEL (0x020) and up
      m_nothing_queued : assume (!act_q || go || !(pending && !pend_prev_q));  // no compare runs
      a_one_request : assert (!(ex_valid && pend_q));
      a_quiet_outside : assert (!ex_valid || act_q);
      a_answer_once : assert (!done_valid || act_q);
      a_start_last : assert (!(ex_valid && !wr_q && ex_addr == '0) || !pending);
      a_taken_own : assert (!taken || (mine && !wr_q));
      a_write_one : assert (!(ex_valid && wr_q) || n_q == 2'd0);
      a_write_no_start : assert (!(done_valid && wr_q) || !started);
      a_forget_write : assert (!forget || wr_q);
      a_prot_unsent : assert (!(ex_valid && wr_q && prot_q));
      a_prot_no_forget : assert (!(forget && prot_q));
      a_prot_answer : assert (!(done_valid && act_q && wr_q) || (done_err == 4'd14) == prot_q);
      c_call : cover (done_valid && started);
      c_write : cover (done_valid && wr_q);
      c_prot : cover (done_valid && wr_q && prot_q);
    end
  end
endmodule

bind op_seq_issue asp_stream_out_chk #(.W(1 + `MP_AXIL_ADDR_W + `MP_AXIL_DATA_W)) u_ex_chk (.clk, .rst_n, .valid(ex_valid), .ready(ex_ready), .data({ex_write, ex_addr, ex_wdata}));
bind op_seq_issue op_seq_issue_chk u_chk (.clk, .rst_n, .go, .rec, .is_write, .pending, .rd_off, .rd_val, .taken, .forget, .done_valid, .done_err, .started, .ex_valid, .ex_ready, .ex_addr, .rsp_valid, .rsp_owner);
