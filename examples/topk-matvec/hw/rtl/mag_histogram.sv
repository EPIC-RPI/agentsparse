// Module:     mag_histogram
// Function:   One counter per magnitude 0..MAX_MAG. While a vector streams past, the
//             counter whose index equals the input magnitude counts up; clear empties all
//             counters. A combinational read port returns the count of one bin.
// Golden:     model/topk_matvec.py::histogram
// Latency:    1 cycle: an input counted in cycle t is visible on rd_count from t+1
// Interfaces: in (in_valid, in_mag), no handshake: one magnitude per cycle when in_valid;
//             clear (pulse); read port rd_bin -> rd_count, combinational
// Parameters: N_BINS, MAG_W, CNT_W

`include "params.svh"

module mag_histogram (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              clear,
    input  logic              in_valid,
    input  logic [`MAG_W-1:0] in_mag,
    input  logic [`MAG_W-1:0] rd_bin,
    output logic [`CNT_W-1:0] rd_count
);

  // count_q[b]: elements with magnitude b so far. Every counter clears in the same cycle
  // and any one of them counts up, so the array is flip-flops, not a RAM.
  logic [`CNT_W-1:0] count_q[`N_BINS];  // register bank: one counter per magnitude bin
  logic [`CNT_W-1:0] count_d[`N_BINS];

  // Every bin is its own counter: it adds one when the input magnitude is its index.
  always_comb begin
    for (int b = 0; b < `N_BINS; b++) begin
      count_d[b] = count_q[b];
      if (clear) count_d[b] = '0;
      else if (in_valid && in_mag == `MAG_W'(b)) count_d[b] = count_q[b] + 1'b1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int b = 0; b < `N_BINS; b++) count_q[b] <= '0;
    end else begin
      for (int b = 0; b < `N_BINS; b++) count_q[b] <= count_d[b];
    end
  end

  assign rd_count = count_q[rd_bin];

endmodule
