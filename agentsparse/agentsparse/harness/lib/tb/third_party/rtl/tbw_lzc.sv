// Test fixture: the vendored PULP `lzc` (combinational; a clock for the bench's grid only).
module tbw_lzc #(
    parameter int unsigned WIDTH = 8,
    parameter bit MODE = 1'b0,
    localparam int unsigned CW = (WIDTH > 1) ? $clog2(WIDTH) : 1
) (
    input  logic             clk,
    input  logic [WIDTH-1:0] in_bits,
    output logic [   CW-1:0] cnt,
    output logic             empty
);
  logic unused_clk;
  assign unused_clk = clk;
  lzc #(
      .WIDTH(WIDTH),
      .MODE (MODE)
  ) u_cell (
      .in_i(in_bits),
      .cnt_o(cnt),
      .empty_o(empty)
  );
endmodule
