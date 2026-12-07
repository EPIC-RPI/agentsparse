// Test fixture: the vendored PULP `stream_fork` (one input stream to N outputs; the payload
// is the input's, shown on every output).
module tbw_stream_fork #(
    parameter int unsigned N = 2,
    parameter int unsigned W = 8
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic [N-1:0] out_valid,
    input  logic [N-1:0] out_ready,
    output logic [W-1:0] out_data
);
  assign out_data = in_data;
  stream_fork #(
      .N_OUP(N)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .valid_i(in_valid),
      .ready_o(in_ready),
      .valid_o(out_valid),
      .ready_i(out_ready)
  );
endmodule
