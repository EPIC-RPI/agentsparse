// Test fixture: the vendored PULP `spill_register` with a W-bit payload and flat stream ports.
module tbw_spill_register #(
    parameter int unsigned W = 8,
    parameter bit BYPASS = 1'b0
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);
  spill_register #(
      .T(logic [W-1:0]),
      .Bypass(BYPASS)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .valid_i(in_valid),
      .ready_o(in_ready),
      .data_i(in_data),
      .valid_o(out_valid),
      .ready_i(out_ready),
      .data_o(out_data)
  );
endmodule
