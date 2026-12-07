// Module:     vb_first
// Function:   The lowest set bit of a word (the vendored common_cells lzc, trailing
//             zeros), registered; one level below vb_top, so a file that instantiates
//             this module needs lzc's package (cf_math_pkg) though it names none.
// Golden:     none (lint fixture)
// Latency:    1 cycle
// Interfaces: in [level]: bits; out [level]: idx, none
// Testbench:  none (lint fixture)
// Parameters: module parameter N
module vb_first #(
    parameter int unsigned N = 8
) (
    input  logic                 clk,
    input  logic [        N-1:0] bits,
    output logic [$clog2(N)-1:0] idx,
    output logic                 none
);

  logic [$clog2(N)-1:0] cnt;
  logic empty;

  lzc #(
      .WIDTH(N),
      .MODE (1'b0)
  ) u_lzc (
      .in_i   (bits),
      .cnt_o  (cnt),
      .empty_o(empty)
  );

  always_ff @(posedge clk) {idx, none} <= {cnt, empty};

endmodule : vb_first
