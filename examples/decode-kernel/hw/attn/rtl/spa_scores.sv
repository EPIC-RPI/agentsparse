// Module:     spa_scores
// Function:   The score store of two frames: a ranked front frame's n_cand scores go into
//             its half (w_par) of two score RAMs (asp_ram_sdp), then spa_bounds finds its
//             tier thresholds over that half and done pulses; the other half (r_par) is
//             read by spa_rank's scan of the back frame (r_sel: when the back frame is the
//             front frame, spa_bounds keeps the half until done).
// Golden:     model/op_spa.py::tier_bounds
// Latency:    n_cand cycles to store (one score a cycle as spa_cent delivers), 1, then
//             spa_bounds (3 cycles and one spa_select per two distinct boundaries) to done
// Interfaces: ctrl [req/resp]: start, done;
//             frame [static]: ranked, n_cand, tier_n, w_par;
//             s [stream]: s_valid, s_ready, s_score;
//             result [level]: mode, thr, take;
//             half [level]: r_par, r_sel;
//             r [memory]: r_addr -> r_data (half r_par, while r_sel)
// Parameters: SCORE_W, N_CAND_MAX
`include "params.svh"

module spa_scores #(
    parameter int unsigned SCORE_W = `SCORE_W,  // bits of a score
    parameter int unsigned N_W = 16,  // bits of n_cand and of a tier count
    parameter int unsigned MAX_TIERS = 4,  // tier entries
    parameter int unsigned CNT_W = $clog2(`N_CAND_MAX + 1),  // bits of a ranked count
    parameter int unsigned AW = $clog2(`N_CAND_MAX)  // score RAM address bits
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         start,    // the front frame's R1 starts
    output logic                         done,     // its thresholds are ready (ranked)
    input  logic                         ranked,
    input  logic [              N_W-1:0] n_cand,
    input  logic [    MAX_TIERS*N_W-1:0] tier_n,
    input  logic                         w_par,    // the front frame's half
    input  logic                         s_valid,
    output logic                         s_ready,
    input  logic [          SCORE_W-1:0] s_score,
    output logic [      MAX_TIERS*2-1:0] mode,
    output logic [MAX_TIERS*SCORE_W-1:0] thr,
    output logic [  MAX_TIERS*CNT_W-1:0] take,
    input  logic                         r_par,    // the back frame's half
    input  logic                         r_sel,    // spa_rank reads it (its thresholds are ready)
    input  logic [               AW-1:0] r_addr,
    output logic [          SCORE_W-1:0] r_data
);

  localparam int unsigned HALVES = 2;  // one half per frame in flight

  typedef enum logic [1:0] {
    IDLE,
    COLLECT,
    BOUND
  } state_e;

  state_e state_q, state_d;
  logic [N_W-1:0] idx_q, idx_d;
  logic b_start, b_done, store;
  logic [AW-1:0] b_addr;
  logic [HALVES*SCORE_W-1:0] rd_data;

  assign s_ready = (state_q == COLLECT) && (idx_q != n_cand);
  assign store   = s_valid && s_ready;

  always_comb begin
    state_d = state_q;
    idx_d   = idx_q;
    b_start = 1'b0;
    case (state_q)
      IDLE:
      if (start && ranked) begin
        idx_d   = '0;
        state_d = COLLECT;
      end
      COLLECT:
      if (idx_q == n_cand) begin
        b_start = 1'b1;
        state_d = BOUND;
      end else if (store) idx_d = idx_q + N_W'(1);
      default: if (b_done) state_d = IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      idx_q   <= '0;
    end else begin
      state_q <= state_d;
      idx_q   <= idx_d;
    end
  end

  for (genvar h = 0; h < HALVES; h++) begin : gen_half
    asp_ram_sdp #(
        .AW(AW),
        .DW(SCORE_W)
    ) u_ram (
        .clk,
        .wr_en  (store && w_par == 1'(h)),
        .wr_addr(AW'(idx_q)),
        .wr_data(s_score),
        .rd_addr((r_sel && r_par == 1'(h)) ? r_addr : b_addr),
        .rd_data(rd_data[h*SCORE_W+:SCORE_W])
    );
  end

  spa_bounds u_bounds (
      .clk,
      .rst_n,
      .start(b_start),
      .done(b_done),
      .n_cand,
      .tier_n,
      .mode,
      .thr,
      .take,
      .rd_addr(b_addr),
      .rd_data(w_par ? rd_data[SCORE_W+:SCORE_W] : rd_data[0+:SCORE_W]),
      .h_clear(start),  // the first digit's histogram counts the scores as they are stored
      .h_valid(store),
      .h_score(s_score)
  );

  assign r_data = r_par ? rd_data[SCORE_W+:SCORE_W] : rd_data[0+:SCORE_W];
  assign done   = b_done;

endmodule : spa_scores
