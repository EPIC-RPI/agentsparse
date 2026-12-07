// Test fixture: the vendored PULP `popcount` (combinational; a clock for the bench's grid).
module tbw_popcount #(
    parameter int unsigned WIDTH = 8,
    localparam int unsigned PW = $clog2(WIDTH) + 1
) (
    input  logic             clk,
    input  logic [WIDTH-1:0] in_bits,
    output logic [   PW-1:0] count
);
  logic unused_clk;
  assign unused_clk = clk;
  popcount #(
      .INPUT_WIDTH(WIDTH)
  ) u_cell (
      .data_i(in_bits),
      .popcount_o(count)
  );
endmodule
