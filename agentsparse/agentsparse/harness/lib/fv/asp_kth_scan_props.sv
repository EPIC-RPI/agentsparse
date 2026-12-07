// Properties: asp_kth_scan (asp prove --library asp_kth_scan; live assertions in every
//             simulation that instantiates it).
// prove:      N_BINS=4 CNT_W=3
// prove:      N_BINS=5 CNT_W=2
//
// Whatever the histogram returns on the read port: done is a one-cycle pulse, only for an
// accepted start and at most N_BINS + 2 cycles after it; the read pointer and thr stay
// inside the histogram; take never exceeds k; fewer implies thr = 0. The caller's rules,
// assumed in a proof and checked in simulation: start only when idle, k stable until done.

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values (a proof has no reset)
module asp_kth_scan_props #(
    parameter int unsigned N_BINS = 2,  // bins
    parameter int unsigned CNT_W = 1,  // count bits
    parameter int unsigned MAG_W = 1  // bin index bits
) (
    input logic             clk,
    input logic             rst_n,
    input logic             start,
    input logic [CNT_W-1:0] k,
    input logic [MAG_W-1:0] rd_bin,
    input logic             done,
    input logic [MAG_W-1:0] thr,
    input logic [CNT_W-1:0] take,
    input logic             fewer
);

  logic seen_q = 1'b0;  // a reset has passed
  logic busy_q = 1'b0;  // a start was accepted and its done has not come
  // wide enough for N_BINS + 3 (one past the bound, where it saturates): an 8-bit count
  // wrapped a 256-bin scan's bound to 2 and failed every simulation of it
  localparam int unsigned AGE_W = $clog2(N_BINS + 4);
  localparam logic [AGE_W-1:0] AGE_MAX = '1;  // saturates here (> N_BINS + 2)
  logic [AGE_W-1:0] age_q = '0;  // cycles since that start
  logic [CNT_W-1:0] k_q = '0;  // its k
  logic done_q = 1'b0;  // done in the previous cycle
  logic live;

  assign live = rst_n && seen_q;

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    done_q <= live && done;
    if (!rst_n) begin
      busy_q <= 1'b0;
      age_q  <= '0;
      k_q    <= '0;
    end else if (!busy_q || done) begin  // idle (done: idle already, a start is taken)
      busy_q <= start;
      age_q  <= AGE_W'(1);
      if (start) k_q <= k;
    end else if (age_q != AGE_MAX) begin
      age_q <= age_q + 1'b1;
    end
  end

  // checked at the clock edge: an input a testbench drives mid-cycle is seen as the
  // module samples it
  always @(posedge clk) begin
    if (live && busy_q) begin
      m_start_when_idle : assume (!start || done);
      m_k_stable : assume (k == k_q);
    end
    if (live) begin
      c_scan : cover (done && !fewer);
      c_fewer : cover (done && fewer);
      a_done_after_start : assert (!done || busy_q);
      a_bounded : assert (!busy_q || int'(age_q) <= int'(N_BINS + 2));
      a_rd_bin : assert (int'(rd_bin) < int'(N_BINS));
      a_thr : assert (int'(thr) < int'(N_BINS));
      if (done) a_take : assert (take <= k_q);
      if (done && fewer) a_fewer_at_0 : assert (thr == '0);
      if (done_q) a_pulse : assert (!done);
    end
  end

endmodule

bind asp_kth_scan asp_kth_scan_props #(.N_BINS(N_BINS), .CNT_W(CNT_W), .MAG_W(MAG_W)) u_props (.*);
/* verilator lint_on PROCASSINIT */
