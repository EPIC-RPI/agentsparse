// Module:     spa_bounds
// Function:   The thresholds of a ranked frame's tiers: per tier i the cumulative count
//             C_i = n_0 + .. + n_i decides a mode: none (C_i = 0), all (C_i >= n_cand), or
//             a threshold, the C_i-th largest score and its tie budget. The distinct
//             boundaries inside (0, n_cand) go to spa_select LANES at a time, lowest tier
//             first, so that one set of radix passes finds them together; a boundary equal
//             to the one before copies its result at the end instead of taking a lane.
// Golden:     model/op_spa.py::kth_select
// Latency:    3 cycles plus one spa_select per LANES distinct boundaries inside (0, n_cand)
//             (and 1 cycle each) from start to the done pulse; the results held until the
//             next start
// Interfaces: ctrl [req/resp]: start, done;
//             frame [static]: n_cand, tier_n;
//             result [level]: mode, thr, take;
//             ram [memory]: rd_addr, rd_data (registered read, 1 cycle);
//             h [valid-only]: h_clear, h_valid, h_score (to spa_select)
// Parameters: SCORE_W, N_CAND_MAX
`include "params.svh"

module spa_bounds #(
    parameter int unsigned SCORE_W = `SCORE_W,  // bits of a score
    parameter int unsigned N_W = 16,  // bits of n_cand and of a tier count
    parameter int unsigned MAX_TIERS = 4,  // tier entries
    parameter int unsigned CNT_W = $clog2(`N_CAND_MAX + 1),  // bits of a ranked count
    parameter int unsigned AW = $clog2(`N_CAND_MAX),  // score RAM address bits
    // boundaries a select finds together: the kernel's budgets have two tiers (8-bit pages,
    // then 4-bit), so two lanes find both in one set of passes; a table with more distinct
    // boundaries takes another select
    parameter int unsigned LANES = 2
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         start,
    output logic                         done,
    input  logic [              N_W-1:0] n_cand,
    input  logic [    MAX_TIERS*N_W-1:0] tier_n,
    output logic [      MAX_TIERS*2-1:0] mode,     // per tier: 0 none, 1 all, 2 threshold
    output logic [MAX_TIERS*SCORE_W-1:0] thr,
    output logic [  MAX_TIERS*CNT_W-1:0] take,
    output logic [               AW-1:0] rd_addr,
    input  logic [          SCORE_W-1:0] rd_data,
    input  logic                         h_clear,  // the frame's scores as they are stored
    input  logic                         h_valid,
    input  logic [          SCORE_W-1:0] h_score
);

  localparam int unsigned C_W = N_W + $clog2(MAX_TIERS);  // a cumulative count
  localparam logic [1:0] M_NONE = 2'd0, M_ALL = 2'd1, M_THR = 2'd2;  // modes

  typedef enum logic [2:0] {
    IDLE,
    PLAN,
    ROUND,
    SELECT,
    FINISH
  } state_e;

  state_e state_q, state_d;
  logic [MAX_TIERS*2-1:0] mode_q, mode_d, mode_p;
  logic [MAX_TIERS*SCORE_W-1:0] thr_q, thr_d;
  logic [MAX_TIERS*CNT_W-1:0] take_q, take_d;
  logic [MAX_TIERS*C_W-1:0] cum, cum_q;  // the counts are static per frame: registered
  logic [MAX_TIERS-1:0] own, own_q, own_d;  // tiers with a boundary of their own
  logic [MAX_TIERS-1:0] pend_q, pend_d, rem;  // own tiers whose select has not run
  logic [LANES*MAX_TIERS-1:0] pick, pick_q, pick_d;  // per lane its tier (one-hot) or none
  logic [  LANES*CNT_W-1:0] sel_k;
  logic [LANES*SCORE_W-1:0] sel_thr;
  logic [  LANES*CNT_W-1:0] sel_take;
  logic done_q, done_d, sel_start, sel_done, got;

  always_comb begin
    cum = '0;
    for (int unsigned i = 0; i < MAX_TIERS; i++) begin
      cum[i*C_W+:C_W] = C_W'(tier_n[i*N_W+:N_W]) + ((i == 0) ? '0 : cum[((i==0)?0 : i-1)*C_W+:C_W]);
    end
  end

  // every tier's mode at once; C_i never falls with i, so a threshold tier whose count
  // equals the tier before shares that tier's boundary
  always_comb begin
    for (int unsigned i = 0; i < MAX_TIERS; i++) begin
      if (cum_q[i*C_W+:C_W] == '0) mode_p[i*2+:2] = M_NONE;
      else if (cum_q[i*C_W+:C_W] >= C_W'(n_cand)) mode_p[i*2+:2] = M_ALL;
      else mode_p[i*2+:2] = M_THR;
      own[i] = (mode_p[i*2+:2] == M_THR)
          && (i == 0 || cum_q[i*C_W+:C_W] != cum_q[((i==0)?0 : i-1)*C_W+:C_W]);
    end
  end

  // a round's picks: the lowest pending tiers, one a lane; a lane left without one idles
  always_comb begin
    rem   = pend_q;
    pick  = '0;
    sel_k = '0;
    for (int unsigned l = 0; l < LANES; l++) begin
      got = 1'b0;
      for (int unsigned i = 0; i < MAX_TIERS; i++) begin
        if (rem[i] && !got) begin
          got = 1'b1;
          pick[l*MAX_TIERS+i] = 1'b1;
          sel_k[l*CNT_W+:CNT_W] = CNT_W'(cum_q[i*C_W+:C_W]);
        end
      end
      rem = rem & ~pick[l*MAX_TIERS+:MAX_TIERS];
    end
  end

  always_comb begin
    state_d   = state_q;
    mode_d    = mode_q;
    thr_d     = thr_q;
    take_d    = take_q;
    own_d     = own_q;
    pend_d    = pend_q;
    pick_d    = pick_q;
    done_d    = 1'b0;
    sel_start = 1'b0;
    case (state_q)
      IDLE: if (start) state_d = PLAN;
      PLAN: begin  // a none or all tier keeps its thr and take of before (never read)
        mode_d  = mode_p;
        own_d   = own;
        pend_d  = own;
        state_d = (own != '0) ? ROUND : FINISH;
      end
      ROUND: begin
        sel_start = 1'b1;
        pick_d    = pick;
        pend_d    = rem;
        state_d   = SELECT;
      end
      SELECT:
      if (sel_done) begin
        for (int unsigned i = 0; i < MAX_TIERS; i++) begin
          for (int unsigned l = 0; l < LANES; l++) begin
            if (pick_q[l*MAX_TIERS+i])
              {thr_d[i*SCORE_W+:SCORE_W], take_d[i*CNT_W+:CNT_W]} = {
                sel_thr[l*SCORE_W+:SCORE_W], sel_take[l*CNT_W+:CNT_W]
              };
          end
        end
        state_d = (pend_q != '0) ? ROUND : FINISH;
      end
      default: begin  // FINISH: a shared boundary's tiers copy the first, in tier order
        for (int unsigned i = 1; i < MAX_TIERS; i++) begin
          if (mode_q[i*2+:2] == M_THR && !own_q[i]) begin
            thr_d[i*SCORE_W+:SCORE_W] = thr_d[(i-1)*SCORE_W+:SCORE_W];
            take_d[i*CNT_W+:CNT_W] = take_d[(i-1)*CNT_W+:CNT_W];
          end
        end
        done_d  = 1'b1;
        state_d = IDLE;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      mode_q  <= '0;
      thr_q   <= '0;
      take_q  <= '0;
      own_q   <= '0;
      pend_q  <= '0;
      pick_q  <= '0;
      done_q  <= 1'b0;
      cum_q   <= '0;
    end else begin
      state_q <= state_d;
      mode_q  <= mode_d;
      thr_q   <= thr_d;
      take_q  <= take_d;
      own_q   <= own_d;
      pend_q  <= pend_d;
      pick_q  <= pick_d;
      done_q  <= done_d;
      cum_q   <= cum;
    end
  end

  spa_select #(
      .LANES(LANES)
  ) u_select (
      .clk,
      .rst_n,
      .start(sel_start),
      .k(sel_k),
      .n(CNT_W'(n_cand)),
      .done(sel_done),
      .thr(sel_thr),
      .take(sel_take),
      .rd_addr,
      .rd_data,
      .h_clear,
      .h_valid,
      .h_score
  );

  assign done = done_q;
  assign mode = mode_q;
  assign thr  = thr_q;
  assign take = take_q;

endmodule : spa_bounds
