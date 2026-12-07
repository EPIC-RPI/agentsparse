// Module:     fx_top
// Function:   LANES lanes behind a FIFO: a word popped from the FIFO goes to every lane.
// Golden:     model/fx.py::top
// Latency:    2 cycles
// Interfaces: push_valid/push_ready/push_data (stream in); sums out; count_out
// Parameters: LANES, W, DEPTH

`include "params.svh"

module fx_top (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  push_valid,
    output logic                  push_ready,
    input  logic [        `W-1:0] push_data,
    output logic [`LANES*`W-1:0]  sums,
    output logic [           7:0] count_out
);

  logic pop_valid;
  logic [`W-1:0] pop_data;
  logic [$clog2(`DEPTH+1)-1:0] count;
  logic [7:0] count_d, count_q;  // words popped so far

  asp_fifo #(
      .WIDTH(`W),
      .DEPTH(`DEPTH)
  ) u_fifo (
      .clk       (clk),
      .rst_n     (rst_n),
      .push_valid(push_valid),
      .push_ready(push_ready),
      .push_data (push_data),
      .pop_valid (pop_valid),
      .pop_ready (1'b1),
      .pop_data  (pop_data),
      .count     (count)
  );

  for (genvar i = 0; i < `LANES; i++) begin : g_lane
    fx_lane #(
        .WIDTH(`W)
    ) u_lane (
        .clk     (clk),
        .rst_n   (rst_n),
        .in_valid(pop_valid),
        .in_data (pop_data),
        .acc     (sums[i*`W+:`W])
    );
  end

  always_comb count_d = count_q + 8'(pop_valid);

  always_ff @(posedge clk) begin
    if (!rst_n) count_q <= '0;
    else count_q <= count_d;
  end

  assign count_out = count_q;

endmodule
