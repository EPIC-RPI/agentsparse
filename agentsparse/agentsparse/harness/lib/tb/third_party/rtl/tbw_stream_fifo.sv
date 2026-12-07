// Test fixture: the vendored PULP `stream_fifo` with flat stream ports.
module tbw_stream_fifo #(
    parameter int unsigned W = 8,
    parameter int unsigned DEPTH = 4,
    parameter bit FALL_THROUGH = 1'b0,
    localparam int unsigned AD = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          in_valid,
    output logic          in_ready,
    input  logic [ W-1:0] in_data,
    output logic          out_valid,
    input  logic          out_ready,
    output logic [ W-1:0] out_data,
    output logic [AD-1:0] usage
);
  stream_fifo #(
      .FALL_THROUGH(FALL_THROUGH),
      .DATA_WIDTH(W),
      .DEPTH(DEPTH)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .flush_i(1'b0),
      .testmode_i(1'b0),
      .usage_o(usage),
      .data_i(in_data),
      .valid_i(in_valid),
      .ready_o(in_ready),
      .data_o(out_data),
      .valid_o(out_valid),
      .ready_i(out_ready)
  );
endmodule
