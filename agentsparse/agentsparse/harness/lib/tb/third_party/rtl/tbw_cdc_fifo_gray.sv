// Test fixture: the vendored PULP `cdc_fifo_gray` between two clocks, flat stream ports.
module tbw_cdc_fifo_gray #(
    parameter int unsigned W = 8,
    parameter int LOG_DEPTH = 2,
    parameter int SYNC_STAGES = 2
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    input  logic         dst_clk,
    input  logic         dst_rst_n,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);
  cdc_fifo_gray #(
      .WIDTH(W),
      .LOG_DEPTH(LOG_DEPTH),
      .SYNC_STAGES(SYNC_STAGES)
  ) u_cell (
      .src_rst_ni(rst_n),
      .src_clk_i(clk),
      .src_data_i(in_data),
      .src_valid_i(in_valid),
      .src_ready_o(in_ready),
      .dst_rst_ni(dst_rst_n),
      .dst_clk_i(dst_clk),
      .dst_data_o(out_data),
      .dst_valid_o(out_valid),
      .dst_ready_i(out_ready)
  );
endmodule
