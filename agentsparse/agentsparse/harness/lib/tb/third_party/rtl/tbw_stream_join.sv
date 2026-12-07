// Test fixture: the vendored PULP `stream_join` (N input streams to one; the payload is the
// inputs' data side by side).
module tbw_stream_join #(
    parameter int unsigned N = 2,
    parameter int unsigned W = 8
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic [  N-1:0] in_valid,
    output logic [  N-1:0] in_ready,
    input  logic [N*W-1:0] in_data,
    output logic           out_valid,
    input  logic           out_ready,
    output logic [N*W-1:0] out_data
);
  logic unused;
  assign unused   = clk ^ rst_n;
  assign out_data = in_data;
  stream_join #(
      .N_INP(N)
  ) u_cell (
      .inp_valid_i(in_valid),
      .inp_ready_o(in_ready),
      .oup_valid_o(out_valid),
      .oup_ready_i(out_ready)
  );
endmodule
