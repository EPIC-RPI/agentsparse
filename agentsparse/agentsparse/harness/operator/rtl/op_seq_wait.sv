// Module:     op_seq_wait
// Function:   Waits for one call and checks it as the host runtime does: polls STATUS
//             until the call count is one more than last seen and busy is low, then
//             checks FEED_IDLE and RESULT against the expected bytes, under a watchdog;
//             the count unchanged with busy low is a START the shell never took. On an
//             abort, or when the watchdog expires, it writes SOFT_RESET and waits for the
//             shell to go idle, so no halt leaves a call running. init reads the call
//             count once, at a program's start, and refuses a shell that is still busy.
// Golden:     model/seq.py::wait_check
// Latency:    from go: STATUS polls (one bus read each) until the call is done, then one
//             RESULT read; done 1 cycle after the last response
// Interfaces: control [pulse]: init, go; abort [level]: abort_pend;
//             call [static]: expected, watchdog (log2 cycles, 0: none; both taken at go:
//               the record register moves on to the next record while the call runs);
//             result [valid-only]: done_valid, done_err, done_info;
//             bus [stream]: wt_valid, wt_ready, wt_write, wt_addr, wt_wdata;
//             response [valid-only]: rsp_valid, rsp_owner, rsp_rdata, rsp_err
// Parameters: AXIL_ADDR_W, AXIL_DATA_W (module parameters WD_W, ERR_W: record fields)
`include "mp_params.svh"

module op_seq_wait #(
    parameter int unsigned WD_W  = 6,  // watchdog field: log2 cycles (record word 0 [29:24])
    parameter int unsigned ERR_W = 4,  // halt code bits (model/seq.py ERR_*)
    parameter int unsigned CNT_W = 40  // watchdog counter: 2^40 cycles is an hour at 300 MHz
) (
    input logic clk,
    input logic rst_n,

    input logic                       init,
    input logic                       go,
    input logic                       abort_pend,
    input logic [`MP_AXIL_DATA_W-1:0] expected,
    input logic [           WD_W-1:0] watchdog,

    output logic                       done_valid,
    output logic [          ERR_W-1:0] done_err,
    output logic [`MP_AXIL_DATA_W-1:0] done_info,

    output logic                       wt_valid,
    input  logic                       wt_ready,
    output logic                       wt_write,
    output logic [`MP_AXIL_ADDR_W-1:0] wt_addr,
    output logic [`MP_AXIL_DATA_W-1:0] wt_wdata,
    input  logic                       rsp_valid,
    input  logic                       rsp_owner,
    input  logic [`MP_AXIL_DATA_W-1:0] rsp_rdata,
    input  logic                       rsp_err
);

  localparam int unsigned CALLS_W = 16;  // STATUS[31:16]: calls completed (model/csr.py)
  localparam logic [`MP_AXIL_ADDR_W-1:0] STATUS = 'h004, RESULT = 'h010, SOFT_RESET = 'h018;
  localparam int unsigned BUSY = 0, FEED_IDLE = 3;  // STATUS bits (model/csr.py)
  localparam logic [ERR_W-1:0] E_NONE = 'd0, E_CALLS = 'd4, E_RESULT = 'd5, E_FEED = 'd6;
  localparam logic [ERR_W-1:0] E_WATCHDOG = 'd7, E_AXI = 'd8, E_ABORT = 'd10;
  localparam logic [ERR_W-1:0] E_BUSY = 'd12, E_START = 'd13;

  typedef enum logic [2:0] {
    S_IDLE,
    S_INIT,    // reading STATUS once: the call count at the program's start
    S_POLL,    // reading STATUS until the call is done
    S_RESULT,  // reading RESULT
    S_ABORT,   // writing SOFT_RESET
    S_DRAIN    // reading STATUS until the shell is idle after the abort
  } state_e;

  state_e state_q, state_d;
  logic pending_q, pending_d, mine, done_valid_q, done_valid_d, fired_q, fired_d;
  logic [ERR_W-1:0] err_q, err_d;
  logic [`MP_AXIL_DATA_W-1:0] info_q, info_d;
  logic [CALLS_W-1:0] seen_q, seen_d, calls;
  logic [CNT_W-1:0] wd_q, wd_d;
  logic expired;
  logic [WD_W-1:0] wd_bit;  // the counter bit that ends the wait
  logic [`MP_AXIL_DATA_W-1:0] exp_q, exp_d;  // the call's expected RESULT bytes
  logic [WD_W-1:0] wd_lg_q, wd_lg_d;  // and its watchdog, from go

  assign mine       = rsp_valid && rsp_owner;
  assign calls      = rsp_rdata[`MP_AXIL_DATA_W-1-:CALLS_W];
  assign wd_bit     = (wd_lg_q >= WD_W'(CNT_W)) ? WD_W'(CNT_W - 1) : wd_lg_q;
  assign expired    = wd_lg_q != '0 && wd_q[wd_bit];
  assign wt_valid   = state_q != S_IDLE && !pending_q;
  assign wt_write   = state_q == S_ABORT;
  assign wt_addr    = state_q == S_RESULT ? RESULT : state_q == S_ABORT ? SOFT_RESET : STATUS;
  assign wt_wdata   = `MP_AXIL_DATA_W'(1);
  assign done_valid = done_valid_q;
  assign done_err   = err_q;
  assign done_info  = info_q;

  always_comb begin
    state_d      = state_q;
    pending_d    = pending_q || (wt_valid && wt_ready);
    seen_d       = seen_q;
    wd_d         = (state_q == S_POLL) ? wd_q + CNT_W'(1) : '0;
    done_valid_d = 1'b0;
    err_d        = err_q;
    info_d       = info_q;
    exp_d        = go ? expected : exp_q;
    wd_lg_d      = go ? watchdog : wd_lg_q;
    fired_d      = fired_q && !go;  // the watchdog, not ABORT, ended this call
    if (init) state_d = S_INIT;
    else if (go) state_d = S_POLL;
    else if (mine) begin
      pending_d = 1'b0;
      info_d    = rsp_rdata;
      unique case (state_q)
        S_INIT: begin
          seen_d = calls;
          state_d = S_IDLE;
          done_valid_d = 1'b1;
          err_d = rsp_err ? E_AXI : rsp_rdata[BUSY] ? E_BUSY : E_NONE;
        end
        S_POLL:
        if (rsp_err || (calls != seen_q && calls != seen_q + CALLS_W'(1))) begin
          state_d = S_IDLE;
          done_valid_d = 1'b1;
          err_d = rsp_err ? E_AXI : E_CALLS;
        end else if (calls == seen_q + CALLS_W'(1) && !rsp_rdata[BUSY]) begin
          seen_d  = calls;
          state_d = rsp_rdata[FEED_IDLE] ? S_RESULT : S_IDLE;
          if (!rsp_rdata[FEED_IDLE]) begin
            done_valid_d = 1'b1;
            err_d = E_FEED;
          end
        end else if (calls == seen_q && !rsp_rdata[BUSY]) begin  // never started
          state_d = S_IDLE;
          done_valid_d = 1'b1;
          err_d = E_START;
        end else if (abort_pend || expired) {state_d, fired_d} = {S_ABORT, !abort_pend};
        S_RESULT: begin
          state_d = S_IDLE;
          done_valid_d = 1'b1;
          err_d = rsp_err ? E_AXI : (rsp_rdata == exp_q) ? E_NONE : E_RESULT;
        end
        S_ABORT: state_d = S_DRAIN;
        S_DRAIN:
        if (!rsp_rdata[BUSY]) begin
          seen_d = calls;
          state_d = S_IDLE;
          done_valid_d = 1'b1;
          err_d = fired_q ? E_WATCHDOG : E_ABORT;
        end
        default: state_d = S_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q      <= S_IDLE;
      pending_q    <= 1'b0;
      seen_q       <= '0;
      wd_q         <= '0;
      done_valid_q <= 1'b0;
      err_q        <= E_NONE;
      info_q       <= '0;
      exp_q        <= '0;
      wd_lg_q      <= '0;
      fired_q      <= 1'b0;
    end else begin
      state_q      <= state_d;
      pending_q    <= pending_d;
      seen_q       <= seen_d;
      wd_q         <= wd_d;
      done_valid_q <= done_valid_d;
      err_q        <= err_d;
      info_q       <= info_d;
      exp_q        <= exp_d;
      wd_lg_q      <= wd_lg_d;
      fired_q      <= fired_d;
    end
  end

endmodule : op_seq_wait
