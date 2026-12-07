// Module:     replay_lanes
// Function:   LANES copies of the cell side by side: registers one activation chunk and
//             one weight chunk, applies the cell lane by lane, registers the products.
//             The chunk's tag (first, last, row) travels alongside, delayed to match.
// Golden:     model/replay.py::lane_products
// Latency:    2 + RP_CELL_LATENCY cycles (operand register, cell, product register)
// Interfaces: in [valid-only]: in_valid, in_first, in_last, in_row, in_act, in_wt (no stall;
//               lane i uses bits [i*W +: W] of in_act and in_wt);
//             out [valid-only]: out_valid, out_first, out_last, out_row, out_prod (lane i
//               drives bits [i*PW +: PW] of out_prod)
// Parameters: RP_LANES, RP_W, RP_PW, RP_RES_AW, RP_CELL_LATENCY (replay_params.svh macros of
//             the config.py names without RP_)
`include "replay_params.svh"

module replay_lanes (
    input logic clk,
    input logic rst_n,

    input logic                       in_valid,
    input logic                       in_first,
    input logic                       in_last,
    input logic [     `RP_RES_AW-1:0] in_row,
    input logic [`RP_LANES*`RP_W-1:0] in_act,
    input logic [`RP_LANES*`RP_W-1:0] in_wt,

    output logic                        out_valid,
    output logic                        out_first,
    output logic                        out_last,
    output logic [      `RP_RES_AW-1:0] out_row,
    output logic [`RP_LANES*`RP_PW-1:0] out_prod
);

  localparam int LANES = `RP_LANES;  // cells side by side
  localparam int W = `RP_W;  // operand bits
  localparam int PW = `RP_PW;  // result bits
  localparam int LAT = `RP_CELL_LATENCY;  // cell cycles
  localparam int TAG_W = 2 + `RP_RES_AW;  // {first, last, row}

  // Stage 1: operands.
  logic op_valid_q, op_valid_d;
  logic [TAG_W-1:0] op_tag_q, op_tag_d;
  logic [LANES*W-1:0] act_q, act_d, wt_q, wt_d;

  // The cells, and the tag delayed by the cell latency.
  logic [LANES-1:0] cell_valid;
  logic [LANES*PW-1:0] cell_y;
  logic [TAG_W-1:0] cell_tag;

  // Stage 2: products.
  logic prod_valid_q, prod_valid_d;
  logic [TAG_W-1:0] prod_tag_q, prod_tag_d;
  logic [LANES*PW-1:0] prod_q, prod_d;

  for (genvar i = 0; i < LANES; i++) begin : g_lane
    replay_cell #(
        .W (W),
        .PW(PW)
    ) u_cell (
        .clk      (clk),
        .rst_n    (rst_n),
        .in_valid (op_valid_q),
        .a        (act_q[i*W+:W]),
        .b        (wt_q[i*W+:W]),
        .out_valid(cell_valid[i]),
        .y        (cell_y[i*PW+:PW])
    );
  end

  if (LAT == 0) begin : g_tag_now
    assign cell_tag = op_tag_q;
  end else begin : g_tag_delay
    logic [TAG_W-1:0] dly_q[LAT];
    logic [TAG_W-1:0] dly_d[LAT];
    always_comb begin
      dly_d[0] = op_tag_q;
      for (int k = 1; k < LAT; k++) dly_d[k] = dly_q[k-1];
    end
    always_ff @(posedge clk) begin
      for (int k = 0; k < LAT; k++) dly_q[k] <= dly_d[k];
    end
    assign cell_tag = dly_q[LAT-1];
  end

  always_comb begin
    op_valid_d   = in_valid;
    op_tag_d     = {in_first, in_last, in_row};
    act_d        = in_act;
    wt_d         = in_wt;
    prod_valid_d = &cell_valid;  // every lane is the same cell, so all agree
    prod_tag_d   = cell_tag;
    prod_d       = cell_y;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      op_valid_q   <= 1'b0;
      prod_valid_q <= 1'b0;
    end else begin
      op_valid_q   <= op_valid_d;
      prod_valid_q <= prod_valid_d;
    end
  end

  always_ff @(posedge clk) begin
    op_tag_q   <= op_tag_d;
    act_q      <= act_d;
    wt_q       <= wt_d;
    prod_tag_q <= prod_tag_d;
    prod_q     <= prod_d;
  end

  assign out_valid = prod_valid_q;
  assign {out_first, out_last, out_row} = prod_tag_q;
  assign out_prod = prod_q;

endmodule : replay_lanes
