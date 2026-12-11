// Module:     spa_rank
// Function:   The back frame's selection, emitted in ascending page order as (page, key
//             planes, value planes), then one end marker. A ranked frame waits for its tier
//             thresholds (thr_ok: spa_scores' result for it), latches them, then scans its
//             stored scores (spa_scores' read port): a page is in tier i when its score is
//             above thr_i, or equal and among the first take_i equal ones (ties to the lower
//             page), and the first such i gives its bits. Unranked frames give every
//             candidate tier 0's bits (dense frames 8/8) without reading a score.
// Golden:     model/op_spa.py::rank_pages
// Latency:    ranked: from thr_ok 2 + 1 cycle per candidate; unranked: 1 cycle per
//             candidate; while the output is taken (a score is classified from a register
//             loaded from the RAM's registered read: the scan reads two ahead)
// Interfaces: frame [static]: ranked, dense, n_cand, page_first, np_k, np_v;
//             ctrl [pulse]: start;
//             bounds [level]: thr_ok, mode_i, thr_i, take_i;
//             r [memory]: r_addr -> r_data (the frame's stored scores, registered read);
//             p [stream]: p_valid, p_ready, p_page, p_npk, p_npv, p_end
// Parameters: SCORE_W, N_CAND_MAX
`include "params.svh"

module spa_rank #(
    parameter int unsigned SCORE_W = `SCORE_W,  // bits of a score
    parameter int unsigned N_W = 16,  // bits of n_cand, page_first and a tier count
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned MAX_TIERS = 4,  // tier entries
    parameter int unsigned CNT_W = $clog2(`N_CAND_MAX + 1),  // bits of a ranked count
    parameter int unsigned AW = $clog2(`N_CAND_MAX)  // score RAM address bits
) (
    input logic                      clk,
    input logic                      rst_n,
    input logic                      start,
    input logic                      ranked,
    input logic                      dense,
    input logic [           N_W-1:0] n_cand,
    input logic [           N_W-1:0] page_first,
    input logic [MAX_TIERS*NP_W-1:0] np_k,
    input logic [MAX_TIERS*NP_W-1:0] np_v,

    input  logic                         thr_ok,  // the frame's thresholds are ready
    input  logic [      MAX_TIERS*2-1:0] mode_i,
    input  logic [MAX_TIERS*SCORE_W-1:0] thr_i,
    input  logic [  MAX_TIERS*CNT_W-1:0] take_i,
    output logic [               AW-1:0] r_addr,
    input  logic [          SCORE_W-1:0] r_data,

    output logic            p_valid,
    input  logic            p_ready,
    output logic [   N_W:0] p_page,
    output logic [NP_W-1:0] p_npk,
    output logic [NP_W-1:0] p_npv,
    output logic            p_end
);

  localparam logic [NP_W-1:0] NP_FULL = NP_W'(4);  // 8 bits: four planes
  localparam logic [1:0] M_ALL = 2'd1, M_THR = 2'd2;  // boundary modes (spa_bounds)

  typedef enum logic [2:0] {
    IDLE,
    BOUND,
    READ,
    LOAD,
    CLASS,
    FLAT,
    FINISH
  } state_e;

  state_e state_q, state_d;
  logic [N_W-1:0] idx_q, idx_d;
  logic [MAX_TIERS*2-1:0] mode_q, mode_d;  // the thresholds, latched for the scan
  logic [MAX_TIERS*SCORE_W-1:0] thr_q, thr_d;
  logic [MAX_TIERS*CNT_W-1:0] take_q, take_d, tie_q, tie_d;
  logic pv_q, pv_d, pe_q, pe_d, free, hit, ahead, adv;
  logic [SCORE_W-1:0] sc_q, sc_d;  // the classified candidate's score (registered from r_data)
  logic [N_W-1:0] nx1, nx2;  // the read address one and two candidates ahead
  logic [N_W:0] pp_q, pp_d;
  logic [NP_W-1:0] pk_q, pk_d, pvb_q, pvb_d;
  logic signed [SCORE_W-1:0] s;
  int unsigned tier;

  always_comb begin
    s    = sc_q;
    hit  = 1'b0;
    tier = 0;
    for (int i = MAX_TIERS - 1; i >= 0; i--) begin
      if (mode_q[i*2+:2] == M_ALL || (mode_q[i*2+:2] == M_THR && (s > $signed(
              thr_q[i*SCORE_W+:SCORE_W]
          ) || (s == $signed(
              thr_q[i*SCORE_W+:SCORE_W]
          ) && tie_q[i*CNT_W+:CNT_W] < take_q[i*CNT_W+:CNT_W])))) begin
        hit  = 1'b1;
        tier = i;
      end
    end
  end

  assign free  = !pv_q || p_ready;
  // CLASS classifies sc_q (candidate idx_q) while the RAM's register holds idx_q + 1; the
  // RAM reads idx_q + 2 when this candidate is taken (adv), idx_q + 1 again when not
  assign ahead = (state_q == LOAD) || (state_q == CLASS);
  assign adv   = (state_q == CLASS) && free;
  assign nx1   = idx_q + N_W'(1);
  assign nx2   = idx_q + N_W'(2);
  assign sc_d  = (state_q == LOAD || adv) ? r_data : sc_q;

  always_comb begin
    state_d = state_q;
    idx_d = idx_q;
    tie_d = tie_q;
    pv_d = pv_q && !p_ready;
    pe_d = pe_q;
    pp_d = pp_q;
    pk_d = pk_q;
    pvb_d = pvb_q;
    {mode_d, thr_d, take_d} = {mode_q, thr_q, take_q};
    case (state_q)
      IDLE:
      if (start) begin
        idx_d   = '0;
        tie_d   = '0;
        state_d = ranked ? BOUND : FLAT;
      end
      // the thresholds are latched: spa_scores may find the next frame's while this scan runs
      BOUND:
      if (thr_ok) begin
        {mode_d, thr_d, take_d} = {mode_i, thr_i, take_i};
        state_d = READ;
      end
      READ: state_d = (idx_q == n_cand) ? FINISH : LOAD;  // r_data of idx_q next cycle
      LOAD: state_d = CLASS;  // sc_q takes candidate idx_q, the RAM reads idx_q + 1
      // one candidate per cycle: the RAM's register holds the next candidate while this one
      // is classified (and keeps it while the output is not free)
      CLASS:
      if (free) begin
        for (int unsigned i = 0; i < MAX_TIERS; i++) begin
          if (s == $signed(thr_q[i*SCORE_W+:SCORE_W]))
            tie_d[i*CNT_W+:CNT_W] = tie_q[i*CNT_W+:CNT_W] + CNT_W'(1);
        end
        pv_d = hit;
        pe_d = 1'b0;
        pp_d = (N_W + 1)'(page_first) + (N_W + 1)'(idx_q);
        for (int unsigned i = 0; i < MAX_TIERS; i++) begin
          if (tier == i) {pk_d, pvb_d} = {np_k[i*NP_W+:NP_W], np_v[i*NP_W+:NP_W]};
        end
        idx_d   = idx_q + N_W'(1);
        state_d = (idx_q + N_W'(1) == n_cand) ? FINISH : CLASS;
      end
      FLAT:
      if (free) begin
        pv_d  = 1'b1;
        pe_d  = (idx_q == n_cand);
        pp_d  = (N_W + 1)'(page_first) + (N_W + 1)'(idx_q);
        pk_d  = dense ? NP_FULL : np_k[0+:NP_W];
        pvb_d = dense ? NP_FULL : np_v[0+:NP_W];
        idx_d = idx_q + N_W'(1);
        if (idx_q == n_cand) state_d = IDLE;
      end
      default:
      if (free) begin
        pv_d    = 1'b1;
        pe_d    = 1'b1;
        state_d = IDLE;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      idx_q   <= '0;
      tie_q   <= '0;
      mode_q  <= '0;
      thr_q   <= '0;
      take_q  <= '0;
      pv_q    <= 1'b0;
      pe_q    <= 1'b0;
      pp_q    <= '0;
      pk_q    <= '0;
      pvb_q   <= '0;
      sc_q    <= '0;
    end else begin
      state_q <= state_d;
      idx_q   <= idx_d;
      tie_q   <= tie_d;
      mode_q  <= mode_d;
      thr_q   <= thr_d;
      take_q  <= take_d;
      pv_q    <= pv_d;
      pe_q    <= pe_d;
      pp_q    <= pp_d;
      pk_q    <= pk_d;
      pvb_q   <= pvb_d;
      sc_q    <= sc_d;
    end
  end

  // the scan's read address: READ the first candidate, LOAD the second, CLASS one or two
  // ahead of the classified one
  assign r_addr  = AW'(!ahead ? idx_q : (adv ? nx2 : nx1));
  assign p_valid = pv_q;
  assign p_end   = pe_q;
  assign p_page  = pp_q;
  assign p_npk   = pk_q;
  assign p_npv   = pvb_q;

endmodule : spa_rank
