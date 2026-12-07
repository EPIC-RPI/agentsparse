// Module:     threshold_scan
// Function:   Finds the K-th largest magnitude T from the histogram: walks the bins from
//             MAX_MAG down, one per cycle, adding counts until the running total reaches
//             K. Also returns take = K - (count above T), the number of elements equal to
//             T that belong to the top K.
// Golden:     model/topk_matvec.py::find_threshold
// Latency:    (MAX_MAG - T + 1) scan cycles + 1: done pulses that many cycles after start
// Interfaces: start (pulse, accepted when idle); histogram read port rd_bin -> rd_count
//             (combinational in the histogram); done (pulse) with thr / take held after it
// Parameters: K, MAX_MAG, MAG_W, CNT_W

`include "params.svh"

module threshold_scan (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              start,
    output logic [`MAG_W-1:0] rd_bin,
    input  logic [`CNT_W-1:0] rd_count,
    output logic              done,
    output logic [`MAG_W-1:0] thr,
    output logic [`CNT_W-1:0] take
);

  typedef enum logic {
    S_IDLE,
    S_SCAN
  } state_t;

  state_t state_d, state_q;
  logic [`MAG_W-1:0] bin_d, bin_q;  // bin being read this cycle
  logic [`CNT_W-1:0] above_d, above_q;  // elements in the bins above bin_q
  logic [`CNT_W-1:0] total;  // elements in bin_q and above
  logic [`MAG_W-1:0] thr_d, thr_q;
  logic [`CNT_W-1:0] take_d, take_q;
  logic done_d, done_q;

  always_comb begin
    total   = above_q + rd_count;  // at most N_IN, fits CNT_W
    state_d = state_q;
    bin_d   = bin_q;
    above_d = above_q;
    thr_d   = thr_q;
    take_d  = take_q;
    done_d  = 1'b0;
    case (state_q)
      S_IDLE:
      if (start) begin
        bin_d   = `MAG_W'(`MAX_MAG);
        above_d = '0;
        state_d = S_SCAN;
      end
      S_SCAN:
      if (total >= `CNT_W'(`K)) begin  // the K-th largest magnitude is in this bin
        thr_d   = bin_q;
        take_d  = `CNT_W'(`K) - above_q;
        done_d  = 1'b1;
        state_d = S_IDLE;
      end else begin
        above_d = total;
        bin_d   = bin_q - 1'b1;
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      bin_q   <= '0;
      above_q <= '0;
      thr_q   <= '0;
      take_q  <= '0;
      done_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      bin_q   <= bin_d;
      above_q <= above_d;
      thr_q   <= thr_d;
      take_q  <= take_d;
      done_q  <= done_d;
    end
  end

  assign rd_bin = bin_q;
  assign done   = done_q;
  assign thr    = thr_q;
  assign take   = take_q;

endmodule
