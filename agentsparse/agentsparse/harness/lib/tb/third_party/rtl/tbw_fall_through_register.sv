// Test fixture: the vendored PULP `fall_through_register` with a W-bit payload and flat stream ports.
module tbw_fall_through_register #(
    parameter int unsigned W = 8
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
  fall_through_register #(
      .T(logic [W-1:0])
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .clr_i(1'b0),
      .testmode_i(1'b0),
      .valid_i(in_valid),
      .ready_o(in_ready),
      .data_i(in_data),
      .valid_o(out_valid),
      .ready_i(out_ready),
      .data_o(out_data)
  );
endmodule
