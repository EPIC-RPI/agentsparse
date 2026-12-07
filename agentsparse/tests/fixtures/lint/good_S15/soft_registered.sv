// Module:     soft_registered
// Function:   Lint fixture: the same soft reset through asp_rst_bridge (registered).
// Golden:     model/fixture.py::soft_registered
// Latency:    1 cycle (the spill register)
// Interfaces: in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data;
//             control [level]: soft_reset
// Parameters: none (module parameter W)

module soft_registered #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         soft_reset,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);
  logic gated_rst_n, cell_rst_n;  // soft-gated reset and the cell's registered reset
  assign gated_rst_n = rst_n && !soft_reset;  // logic before the bridge's flop is fine
  asp_rst_bridge u_rst (
      .clk,
      .rst_n (gated_rst_n),
      .rst_ni(cell_rst_n)
  );

  spill_register #(
      .T(logic [W-1:0])
  ) u_spill (
      .clk_i  (clk),
      .rst_ni (cell_rst_n),
      .valid_i(in_valid),
      .ready_o(in_ready),
      .data_i (in_data),
      .valid_o(out_valid),
      .ready_i(out_ready),
      .data_o (out_data)
  );
endmodule
