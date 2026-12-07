// Module:     asp_histogram
// Function:   One counter per value 0..N_BINS-1. While a frame's magnitudes stream past
//             (one per cycle, no handshake), the counter whose index equals the input
//             counts up; clear empties every counter. A value >= N_BINS is counted
//             nowhere. Counts wrap at CNT_W bits: size CNT_W for the frame's element
//             count. A combinational read port returns one bin's count.
// Golden:     model/asp_histogram.py::histogram
// Latency:    1 cycle: a value counted in cycle t is visible on rd_count from t+1
// Interfaces: clear [level]: clear (one cycle: every bin to 0, wins over in);
//             in [valid-only]: in_valid, in_mag (one value per cycle, no ready);
//             read port [memory]: rd_bin -> rd_count (combinational)
// Parameters: none (module parameters N_BINS, CNT_W, set by each instance)
//
// Lifted from the operator harness's top-k unit (topk_matvec/hw/rtl/tkm_histogram.sv),
// with module parameters instead of params.svh macros. With asp_kth_scan and
// asp_tie_select it finds the k largest magnitudes of a frame in two passes, ties to the
// earlier element.

module asp_histogram #(
    parameter int unsigned N_BINS = 16,  // bins: values 0..N_BINS-1, >= 2
    parameter int unsigned CNT_W = 8,  // bits per count
    localparam int unsigned MAG_W = $clog2(N_BINS)  // bits of a value and a bin index
) (
    input logic clk,
    input logic rst_n,

    input logic             clear,
    input logic             in_valid,
    input logic [MAG_W-1:0] in_mag,

    input  logic [MAG_W-1:0] rd_bin,
    output logic [CNT_W-1:0] rd_count
);

  logic [CNT_W-1:0] count_q[N_BINS];  // count_q[b]: values equal to b so far
  logic [CNT_W-1:0] count_d[N_BINS];

  // Every bin is its own counter: it adds one when the input value is its index.
  always_comb begin
    for (int b = 0; b < N_BINS; b++) begin
      count_d[b] = count_q[b];
      if (clear) count_d[b] = '0;
      else if (in_valid && in_mag == MAG_W'(b)) count_d[b] = count_q[b] + 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int b = 0; b < N_BINS; b++) count_q[b] <= '0;
    end else begin
      for (int b = 0; b < N_BINS; b++) count_q[b] <= count_d[b];
    end
  end

  // A bin index past N_BINS - 1 (N_BINS not a power of two) reads 0.
  if (N_BINS == (1 << MAG_W)) begin : g_full
    assign rd_count = count_q[rd_bin];
  end else begin : g_part
    assign rd_count = (rd_bin < MAG_W'(N_BINS)) ? count_q[rd_bin] : '0;
  end

  if (N_BINS < 2 || CNT_W < 1) begin : gen_check
    $error("asp_histogram: N_BINS must be >= 2 and CNT_W >= 1");
  end

endmodule
