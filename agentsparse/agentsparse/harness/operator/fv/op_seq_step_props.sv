// Properties: op_seq_step (asp prove --harness operator op_seq_step)
// prove:      depth=20
//
// The program counter runs one job at a time: at most one of a fetch, a compare, an
// issue and a wait starts in a cycle, none while the same job is still running, and no
// fetch, compare or issue while the lookahead runs (they share the fetch, the compare and
// the shadow's read port). A CALL is issued only after its compare finished without error
// (its own, or the lookahead's); its wait starts only once its START was answered. After
// any failed check nothing more starts until the next program, and the halt reports that
// check's code with error set; a halt leaves no lookahead running; nothing starts while
// idle; no fetch past the program store. The sub-modules' side is assumed: each answers
// only a job it was given, and the lookahead is busy or prepared only after a wait
// started, prepared until taken. Busy is high the cycle after a START taken while idle
// (the second link of the host gate's start race, op_seq_regs_props.sv).

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module op_seq_step_chk #(
    parameter int unsigned REC_AW  = 9,
    parameter int unsigned N_UNITS = 3
) (
    input logic            clk,
    input logic            rst_n,
    input logic            run_start,
    input logic            fe_go,
    input logic            fe_done,
    input logic [     7:0] rec_head,
    input logic            cmp_go,
    input logic            cmp_done_valid,
    input logic [     3:0] cmp_done_err,
    input logic            is_go,
    input logic            is_done_valid,
    input logic [     3:0] is_done_err,
    input logic            is_started,
    input logic            la_take,
    input logic            la_busy,
    input logic            la_prepared,
    input logic [     3:0] la_err,
    input logic            wt_go,
    input logic            wt_done_valid,
    input logic [     3:0] wt_done_err,
    input logic            tr_valid,
    input logic            tr_written,
    input logic            busy,
    input logic            error,
    input logic [     3:0] code,
    input logic [REC_AW:0] pc
);
  logic seen_q = 1'b0;  // a reset has passed
  logic fe_q = 1'b0, cmp_q = 1'b0, is_q = 1'b0, wt_q = 1'b0, tr_q = 1'b0;  // jobs running
  logic la_q = 1'b0;  // the lookahead was started (by a wait) and not yet taken
  logic prep_q = 1'b0, take_q = 1'b0;  // la_prepared and la_take last cycle
  logic bad_q = 1'b0;  // a check failed in this program
  logic [3:0] bad_code_q = '0;  // the first failed check's code
  logic busy_q = 1'b0;  // busy last cycle
  logic rs_q = 1'b0;  // a START was taken while idle last cycle
  logic go_q = 1'b0;  // a wait (and the lookahead) started last cycle
  logic la_busy_q = 1'b0, la_done_q = 1'b0;  // the lookahead busy last cycle; it finished
  logic live, jobs, fail_now;
  logic [3:0] fail_code;
  assign live = rst_n && seen_q;
  assign jobs = fe_go || cmp_go || is_go || wt_go;
  always_comb begin
    fail_now = 1'b1;
    if (cmp_done_valid && cmp_q && cmp_done_err != '0) fail_code = cmp_done_err;
    else if (is_done_valid && is_done_err != '0) fail_code = is_done_err;
    else if (wt_done_valid && wt_done_err != '0) fail_code = wt_done_err;
    else if (la_take && la_err != '0 && rec_head[3:0] == 4'd1) fail_code = la_err;
    else {fail_now, fail_code} = '0;
  end
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    busy_q <= busy;
    rs_q <= run_start && rst_n;
    prep_q <= la_prepared;
    take_q <= la_take;
    go_q <= wt_go;
    la_busy_q <= la_busy;
    if (wt_go || run_start) la_done_q <= 1'b0;
    else if (la_busy_q && !la_busy) la_done_q <= 1'b1;
    if (!rst_n) {fe_q, cmp_q, is_q, wt_q, tr_q, la_q, bad_q} <= '0;
    else begin
      if (fe_go) fe_q <= 1'b1;
      else if (fe_done) fe_q <= 1'b0;
      if (cmp_go) cmp_q <= 1'b1;
      else if (cmp_done_valid) cmp_q <= 1'b0;
      if (is_go) is_q <= 1'b1;
      else if (is_done_valid) is_q <= 1'b0;
      if (wt_go || run_start) wt_q <= 1'b1;
      else if (wt_done_valid) wt_q <= 1'b0;
      if (tr_valid) tr_q <= 1'b1;
      else if (tr_written) tr_q <= 1'b0;
      if (wt_go) la_q <= 1'b1;
      else if (la_take || run_start) la_q <= 1'b0;
      if (run_start) bad_q <= 1'b0;
      else if (fail_now && !bad_q) {bad_q, bad_code_q} <= {1'b1, fail_code};
    end
  end
  always @(posedge clk) begin
    if (live) begin
      m_fetch_given : assume (!fe_done || fe_q || la_busy);
      m_cmp_given : assume (!cmp_done_valid || cmp_q || la_busy);
      m_issue_given : assume (!is_done_valid || is_q);
      m_started_done : assume (!is_started || is_done_valid);
      m_wait_given : assume (!wt_done_valid || wt_q);
      m_trace_given : assume (!tr_written || tr_q);
      m_ahead_after_wait : assume (!(la_busy || la_prepared) || la_q);
      m_ahead_one : assume (!(la_busy && la_prepared));
      m_ahead_starts : assume (!go_q || la_busy || pc[REC_AW] || &pc[REC_AW-1:0]);
      m_ahead_once : assume (!la_busy || !la_done_q);
      m_ahead_rise : assume (!(la_busy && !la_busy_q) || go_q);  // launched by a wait only
      m_ahead_prep : assume (!(la_prepared && !prep_q) || (la_busy_q && !la_busy));
      m_ahead_lasts : assume (!(la_busy_q && !la_busy) || la_prepared);
      m_ahead_err : assume (!la_prepared || la_err == '0
                            || (rec_head[3:0] == 4'd1 && 32'(rec_head[7:4]) < N_UNITS));
      m_ahead_held : assume (!(prep_q && !take_q) || la_prepared || run_start);
      a_one_job : assert (32'(fe_go) + 32'(cmp_go) + 32'(is_go) + 32'(wt_go) <= 1);
      a_not_with_ahead : assert (!(fe_go || cmp_go || is_go) || !la_busy);
      a_no_overlap : assert (!(fe_go && fe_q) && !(cmp_go && cmp_q) && !(is_go && is_q)
                             && !(wt_go && wt_q));
      a_issue_compared : assert (!(is_go && rec_head[3:0] == 4'd1)
                                 || (cmp_done_valid && cmp_q && cmp_done_err == '0)
                                 || (la_prepared && la_err == '0));
      a_wait_started : assert (!wt_go || (is_done_valid && is_started && is_done_err == '0));
      a_stop_on_fail : assert (!bad_q || !jobs);
      a_report : assert (!(busy_q && !busy && bad_q) || (error && code == bad_code_q));
      a_halt_clean : assert (!(busy_q && !busy) || !la_busy);
      a_quiet_idle : assert (busy || !(jobs || la_take));
      a_fetch_range : assert (!fe_go || !pc[REC_AW]);
      a_busy_after_start : assert (!rs_q || busy);
      c_call : cover (wt_go);
      c_prepared : cover (la_take && rec_head[3:0] == 4'd1);
      c_fail : cover (busy_q && !busy && bad_q);
    end
  end
endmodule

bind op_seq_step op_seq_step_chk #(.REC_AW(REC_AW), .N_UNITS(N_UNITS)) u_chk (.*);
