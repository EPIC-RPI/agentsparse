// Test fixture: the vendored PULP `sync` (a STAGES-flop synchronizer) with flat ports.
module tbw_sync #(
    parameter int unsigned STAGES = 2
) (
    input  logic clk,
    input  logic rst_n,
    input  logic in_bit,
    output logic out_bit
);
  sync #(
      .STAGES(STAGES)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .serial_i(in_bit),
      .serial_o(out_bit)
  );
endmodule
