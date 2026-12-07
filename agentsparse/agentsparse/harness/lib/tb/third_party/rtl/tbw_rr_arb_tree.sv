// Test fixture: the vendored PULP `rr_arb_tree` in valid/ready mode (AxiVldRdy = 1),
// N input streams of W bits flattened into one vector each. LOCK = 1 (LockIn) holds the
// decision while the output is stalled, which the ready/valid rule needs; with LOCK = 0
// the output payload may change under a stall (upstream documents this).
module tbw_rr_arb_tree #(
    parameter int unsigned N = 4,
    parameter int unsigned W = 8,
    parameter bit FAIR = 1'b1,
    parameter bit LOCK = 1'b1,
    localparam int unsigned IW = (N > 1) ? $clog2(N) : 1
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic [  N-1:0] in_valid,
    output logic [  N-1:0] in_ready,
    input  logic [N*W-1:0] in_data,
    output logic           out_valid,
    input  logic           out_ready,
    output logic [  W-1:0] out_data,
    output logic [ IW-1:0] out_idx
);
  rr_arb_tree #(
      .NumIn(N),
      .DataWidth(W),
      .AxiVldRdy(1'b1),
      .LockIn(LOCK),
      .FairArb(FAIR)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .flush_i(1'b0),
      .rr_i('0),
      .req_i(in_valid),
      .gnt_o(in_ready),
      .data_i(in_data),
      .req_o(out_valid),
      .gnt_i(out_ready),
      .data_o(out_data),
      .idx_o(out_idx)
  );
endmodule
