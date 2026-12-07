// Test fixture: the vendored PULP `stream_arbiter` (round robin), N input streams of W bits.
module tbw_stream_arbiter #(
    parameter int unsigned N = 3,
    parameter int unsigned W = 8
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic [  N-1:0] in_valid,
    output logic [  N-1:0] in_ready,
    input  logic [N*W-1:0] in_data,
    output logic           out_valid,
    input  logic           out_ready,
    output logic [  W-1:0] out_data
);
  stream_arbiter #(
      .DATA_T(logic [W-1:0]),
      .N_INP (N)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .inp_data_i(in_data),
      .inp_valid_i(in_valid),
      .inp_ready_o(in_ready),
      .oup_data_o(out_data),
      .oup_valid_o(out_valid),
      .oup_ready_i(out_ready)
  );
endmodule
