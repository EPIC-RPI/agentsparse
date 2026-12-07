// Module:     asp_kth_scan
// Function:   Finds the k-th largest value thr from a histogram: walks the bins from
//             N_BINS-1 down, one per cycle, until the bins passed hold k elements, and
//             returns take = k - (elements above thr), how many elements equal to thr
//             belong to the top k. k = 0 stops at the top bin with take 0. When the bins
//             hold fewer than k elements the walk stops at bin 0 with fewer set and take
//             the count of bin 0 (every element is in the top k). Two stages: the bin's
//             count is registered, then compared with the elements still needed.
// Golden:     model/asp_kth_scan.py::kth_scan
// Golden-timing: model/asp_kth_scan.py::scan_cycles
// Latency:    done pulses (N_BINS - thr) + 2 cycles after start; thr, take and fewer are
//             held from done until the next start (0 after reset)
// Interfaces: ctrl [level]: start (pulse, accepted when idle; k stable until done), k;
//             histogram [memory]: rd_bin -> rd_count (combinational in the histogram);
//             result [level]: done (pulse), thr, take, fewer
// Parameters: none (module parameters N_BINS, CNT_W, set by each instance)
//
// Lifted from the operator harness's top-k unit (topk_matvec/hw/rtl/tkm_threshold.sv,
// the copy with the scan's timing trap fixed: the decision is one compare between
// registers, no adder in front of it), with module parameters and the fewer-than-k case added
// (the original walked bin 0 forever when k exceeded the elements counted).

module asp_kth_scan #(
    parameter int unsigned N_BINS = 16,  // histogram bins, >= 2
    parameter int unsigned CNT_W = 8,  // bits of a count and of k
    localparam int unsigned MAG_W = $clog2(N_BINS)  // bits of a bin index
) (
    input logic clk,
    input logic rst_n,

    input logic             start,
    input logic [CNT_W-1:0] k,

    output logic [MAG_W-1:0] rd_bin,
    input  logic [CNT_W-1:0] rd_count,

    output logic             done,
    output logic [MAG_W-1:0] thr,
    output logic [CNT_W-1:0] take,
    output logic             fewer
);

  typedef enum logic {
    S_IDLE,
    S_SCAN
  } state_e;

  state_e state_q, state_d;
  // stage 1: read one bin per cycle, from the top down, whatever the decision
  logic [MAG_W-1:0] bin_q, bin_d;  // bin read this cycle
  // stage 2: that bin's count, registered, against the elements still needed
  logic v_q, v_d;  // cnt_q holds a bin's count
  logic [MAG_W-1:0] cbin_q, cbin_d;  // the bin cnt_q belongs to
  logic [CNT_W-1:0] cnt_q, cnt_d;
  logic [CNT_W-1:0] need_q, need_d;  // k minus the elements in the bins above cbin_q
  logic [MAG_W-1:0] thr_q, thr_d;
  logic [CNT_W-1:0] take_q, take_d;
  logic done_q, done_d, fewer_q, fewer_d, found, empty;

  // The decision is one compare between registers: no adder in front of it.
  assign found = v_q && (cnt_q >= need_q);
  assign empty = v_q && !found && (cbin_q == '0);  // bin 0 passed: fewer than k

  always_comb begin
    state_d = state_q;
    bin_d   = (bin_q == '0) ? bin_q : bin_q - 1'b1;  // the walk never passes bin 0
    v_d     = (state_q == S_SCAN) && !found && !empty;
    cbin_d  = bin_q;
    cnt_d   = rd_count;
    need_d  = v_q ? need_q - cnt_q : need_q;
    thr_d   = thr_q;
    take_d  = take_q;
    fewer_d = fewer_q;
    done_d  = 1'b0;
    case (state_q)
      S_IDLE:
      if (start) begin
        bin_d   = MAG_W'(N_BINS - 1);
        need_d  = k;
        state_d = S_SCAN;
      end
      S_SCAN:
      if (found || empty) begin  // the k-th largest value is in bin cbin_q
        thr_d   = cbin_q;
        take_d  = found ? need_q : cnt_q;
        fewer_d = empty;
        done_d  = 1'b1;
        state_d = S_IDLE;
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      bin_q   <= '0;
      v_q     <= 1'b0;
      need_q  <= '0;
      thr_q   <= '0;
      take_q  <= '0;
      fewer_q <= 1'b0;
      done_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      bin_q   <= bin_d;
      v_q     <= v_d;
      need_q  <= need_d;
      thr_q   <= thr_d;
      take_q  <= take_d;
      fewer_q <= fewer_d;
      done_q  <= done_d;
    end
  end

  always_ff @(posedge clk) begin  // datapath registers: valid only with v_q
    cbin_q <= cbin_d;
    cnt_q  <= cnt_d;
  end

  assign rd_bin = bin_q;
  assign done   = done_q;
  assign thr    = thr_q;
  assign take   = take_q;
  assign fewer  = fewer_q;

  if (N_BINS < 2 || CNT_W < 1) begin : gen_check
    $error("asp_kth_scan: N_BINS must be >= 2 and CNT_W >= 1");
  end

endmodule
