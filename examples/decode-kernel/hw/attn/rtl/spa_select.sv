// Module:     spa_select
// Function:   For up to LANES boundaries k_l (1 <= k_l <= n) at once, the k_l-th largest of
//             the n scores in the score RAM and its tie budget take_l (how many scores
//             equal to it are among the top k_l), by radix select in shared passes: per
//             digit of RADIX_W bits, most significant first, one stream of the scores feeds
//             one histogram per lane (the digit of every score whose higher digits equal
//             that lane's prefix), and one asp_kth_scan per lane walks its bins down to the
//             lane's k-th; its take is the lane's next k. The first digit's histograms are
//             counted as the scores are stored (h stream), so the first pass after a store
//             reads no RAM; a later select streams it. Signed scores: the sign bit flipped.
//             A lane with k = 0 idles (its result is not used).
// Golden:     model/op_spa.py::kth_select
// Latency:    from start to the done pulse, per pass the slowest lane's scan, (2^RADIX_W -
//             digit) + 3 cycles, plus n + 5 for each pass that streams: every pass but the
//             first after a store; thr and take held until the next start
// Interfaces: ctrl [req/resp]: start, k, n, done, thr, take;
//             h [valid-only]: h_clear, h_valid, h_score (the frame's scores as stored);
//             ram [memory]: rd_addr, rd_data (registered read, 1 cycle)
// Parameters: SCORE_W, RADIX_W, N_CAND_MAX
`include "params.svh"

module spa_select #(
    parameter int unsigned SCORE_W = `SCORE_W,  // bits of a score
    parameter int unsigned RADIX_W = `RADIX_W,  // bits of one digit
    parameter int unsigned N_MAX = `N_CAND_MAX,  // scores at most
    parameter int unsigned CNT_W = $clog2(`N_CAND_MAX + 1),  // bits of a count, k and n
    parameter int unsigned AW = $clog2(`N_CAND_MAX),  // score RAM address bits
    parameter int unsigned LANES = 2  // boundaries found in the same passes
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     start,
    input  logic [LANES*  CNT_W-1:0] k,
    input  logic [        CNT_W-1:0] n,
    output logic                     done,
    output logic [LANES*SCORE_W-1:0] thr,      // per lane, signed
    output logic [LANES*  CNT_W-1:0] take,
    output logic [           AW-1:0] rd_addr,
    input  logic [      SCORE_W-1:0] rd_data,
    // the frame's scores as spa_rank stores them (the first digit's histograms)
    input  logic                     h_clear,
    input  logic                     h_valid,
    input  logic [      SCORE_W-1:0] h_score
);

  localparam int unsigned PASSES = SCORE_W / RADIX_W;  // digits of a score
  localparam int unsigned N_BINS = 1 << RADIX_W;  // histogram bins
  localparam int unsigned P_W = $clog2(PASSES + 1);  // bits of the pass count
  localparam logic [SCORE_W-1:0] SIGN = SCORE_W'(1) << (SCORE_W - 1);  // the flipped bit

  typedef enum logic [2:0] {
    IDLE,
    CLEAR,
    STREAM,
    SCAN,
    WAIT
  } state_e;

  state_e state_q, state_d;
  logic [P_W-1:0] pass_q, pass_d;
  logic [CNT_W-1:0] idx_q, idx_d;
  logic [LANES*CNT_W-1:0] kc_q, kc_d;  // per lane: the k of this pass
  logic [LANES*SCORE_W-1:0] pre_q, pre_d;  // per lane: the digits found so far
  logic [SCORE_W-1:0] key;
  logic [LANES-1:0] hv_q, hv_d, match, sd_q, sd_d, scan_done;
  logic [RADIX_W-1:0] dg_q, dg_d, digit;
  logic rv_q, rv_d, done_q, done_d, clear, scan_start, all_done;
  logic fresh_q, fresh_d;  // the histograms hold the stored scores' first digits
  logic [LANES*RADIX_W-1:0] scan_thr;
  logic [LANES*CNT_W-1:0] scan_take;
  logic [LANES-1:0] fewer;  // never set: k <= n is the caller's rule

  // the digit of this pass, and per lane whether the higher digits match its prefix: one
  // constant slice per pass (a variable shift here was the critical path, decisions
  // 2026-11-23); a stored score's first digit (constant slice) takes the same register,
  // as the store and the passes never overlap
  always_comb begin
    key   = rd_data ^ SIGN;
    digit = '0;
    match = '0;
    for (int unsigned p = 0; p < PASSES; p++) begin
      if (pass_q == P_W'(p)) begin
        digit = key[(PASSES-1-p)*RADIX_W+:RADIX_W];
        for (int unsigned l = 0; l < LANES; l++) begin
          match[l] = (p == 0) || ((key >> ((PASSES - p) * RADIX_W))
                                  == (pre_q[l*SCORE_W+:SCORE_W] >> ((PASSES - p) * RADIX_W)));
        end
      end
    end
    dg_d = h_valid ? {~h_score[SCORE_W-1], h_score[SCORE_W-2-:RADIX_W-1]} : digit;
    hv_d = {LANES{h_valid}} | ({LANES{rv_q}} & match);
  end

  assign all_done = &(sd_q | scan_done);  // every lane's scan of this pass has ended

  always_comb begin
    state_d    = state_q;
    pass_d     = pass_q;
    idx_d      = idx_q;
    kc_d       = kc_q;
    pre_d      = pre_q;
    sd_d       = sd_q | scan_done;
    rv_d       = 1'b0;
    done_d     = 1'b0;
    clear      = 1'b0;
    scan_start = 1'b0;
    fresh_d    = fresh_q || h_clear;
    case (state_q)
      IDLE:
      if (start) begin  // after a store the first pass scans the histograms counted then
        pass_d  = '0;
        kc_d    = k;
        pre_d   = '0;
        state_d = fresh_q ? SCAN : CLEAR;
      end
      CLEAR: begin
        clear   = 1'b1;
        fresh_d = 1'b0;
        idx_d   = '0;
        state_d = STREAM;
      end
      STREAM: begin
        rv_d = (idx_q < n);  // rd_data of idx_q arrives next cycle
        if (idx_q < n) idx_d = idx_q + CNT_W'(1);
        else if (!rv_q && hv_q == '0) state_d = SCAN;
      end
      SCAN: begin
        scan_start = 1'b1;
        sd_d       = '0;
        state_d    = WAIT;
      end
      default:
      if (all_done) begin  // the scans hold thr and take from their done to their next start
        kc_d = scan_take;
        for (int unsigned l = 0; l < LANES; l++) begin
          for (int unsigned p = 0; p < PASSES; p++) begin
            if (pass_q == P_W'(p))
              pre_d[l*SCORE_W+:SCORE_W] = pre_q[l*SCORE_W+:SCORE_W]
                  | (SCORE_W'(scan_thr[l*RADIX_W+:RADIX_W]) << ((PASSES - 1 - p) * RADIX_W));
          end
        end
        pass_d = pass_q + P_W'(1);
        if (pass_q == P_W'(PASSES - 1)) begin
          state_d = IDLE;
          done_d  = 1'b1;
        end else state_d = CLEAR;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      pass_q  <= '0;
      idx_q   <= '0;
      kc_q    <= '0;
      pre_q   <= '0;
      rv_q    <= 1'b0;
      hv_q    <= '0;
      dg_q    <= '0;
      sd_q    <= '0;
      fresh_q <= 1'b0;
      done_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      pass_q  <= pass_d;
      idx_q   <= idx_d;
      kc_q    <= kc_d;
      pre_q   <= pre_d;
      rv_q    <= rv_d;
      hv_q    <= hv_d;
      dg_q    <= dg_d;
      sd_q    <= sd_d;
      fresh_q <= fresh_d;
      done_q  <= done_d;
    end
  end

  // one histogram and one scan per lane; a lane's histogram counts the stored scores'
  // first digits (cleared at the frame's start), then the digits its prefix matches
  for (genvar l = 0; l < LANES; l++) begin : gen_lane
    logic [RADIX_W-1:0] rd_bin;
    logic [  CNT_W-1:0] rd_count;

    asp_histogram #(
        .N_BINS(N_BINS),
        .CNT_W (CNT_W)
    ) u_hist (
        .clk,
        .rst_n,
        .clear   (clear || h_clear),
        .in_valid(hv_q[l]),
        .in_mag  (dg_q),
        .rd_bin,
        .rd_count
    );

    asp_kth_scan #(
        .N_BINS(N_BINS),
        .CNT_W (CNT_W)
    ) u_scan (
        .clk,
        .rst_n,
        .start(scan_start),
        .k    (kc_q[l*CNT_W+:CNT_W]),
        .rd_bin,
        .rd_count,
        .done (scan_done[l]),
        .thr  (scan_thr[l*RADIX_W+:RADIX_W]),
        .take (scan_take[l*CNT_W+:CNT_W]),
        .fewer(fewer[l])
    );

    assign thr[l*SCORE_W+:SCORE_W] = pre_q[l*SCORE_W+:SCORE_W] ^ SIGN;
  end

  assign rd_addr = AW'(idx_q);
  assign done    = done_q;
  assign take    = kc_q;

  logic unused;
  assign unused = &{1'b0, fewer, N_MAX[0]};

  // whole digits only: with SCORE_W = 23 and RADIX_W = 6 the low bits were never examined
  // and the selection was wrong without a message (found 2026-11-24)
  if (SCORE_W % RADIX_W != 0) begin : gen_check
    $error("spa_select: SCORE_W must be a multiple of RADIX_W (whole radix passes)");
  end

endmodule : spa_select
