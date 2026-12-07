// Test fixture: the vendored PULP `fifo_v3` (push/pop with full/empty) with flat ports.
module tbw_fifo_v3 #(
    parameter int unsigned W = 8,
    parameter int unsigned DEPTH = 4,
    parameter bit FALL_THROUGH = 1'b0,
    localparam int unsigned AD = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          push,
    input  logic [ W-1:0] push_data,
    input  logic          pop,
    output logic [ W-1:0] pop_data,
    output logic          full,
    output logic          empty,
    output logic [AD-1:0] usage
);
  fifo_v3 #(
      .FALL_THROUGH(FALL_THROUGH),
      .DATA_WIDTH(W),
      .DEPTH(DEPTH)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .flush_i(1'b0),
      .testmode_i(1'b0),
      .full_o(full),
      .empty_o(empty),
      .usage_o(usage),
      .data_i(push_data),
      .push_i(push),
      .data_o(pop_data),
      .pop_i(pop)
  );
endmodule
