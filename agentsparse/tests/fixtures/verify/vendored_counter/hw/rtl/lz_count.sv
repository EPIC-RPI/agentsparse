// Module:     lz_count
// Function:   Counts enabled cycles (vendored PULP counter, asynchronous reset) and
//             reports the leading zeros of the count (vendored PULP lzc).
// Golden:     model/lz_count.py::lz_count
// Latency:    1 cycle: count includes an enabled cycle from the next cycle
// Interfaces: en [level]: en;
//             count [level]: count, zeros, empty
// Parameters: COUNT_W, LZ_W

`include "params.svh"

module lz_count (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                en,
    output logic [`COUNT_W-1:0] count,
    output logic [   `LZ_W-1:0] zeros,
    output logic                empty
);

  logic unused_overflow;

  counter #(
      .WIDTH(`COUNT_W),
      .STICKY_OVERFLOW(1'b0)
  ) u_count (
      .clk_i     (clk),
      .rst_ni    (rst_n),
      .clear_i   (1'b0),
      .en_i      (en),
      .load_i    (1'b0),
      .down_i    (1'b0),
      .d_i       ('0),
      .q_o       (count),
      .overflow_o(unused_overflow)
  );

  lzc #(
      .WIDTH(`COUNT_W),
      .MODE (1'b1)
  ) u_lzc (
      .in_i   (count),
      .cnt_o  (zeros),
      .empty_o(empty)
  );

endmodule
