// Module:     replay_datapath
// Function:   The arithmetic of the replay core without its memories or control: the
//             cell lanes (operand register, LANES cells, product register) feeding the
//             exact reduction (adder-tree register, accumulator). Built only to be costed
//             on its own (cost scope "datapath"): in the core, the RAMs dominate the area.
//             Behaviour: model/replay.py::lane_products, then ::reduce_chunks.
// Golden:     none (structural)
// Latency:    4 + RP_CELL_LATENCY cycles from a chunk to res_valid of its row's last chunk
//             (replay_lanes 2 + RP_CELL_LATENCY, replay_reduce 2)
// Interfaces: in [valid-only]: in_valid, in_first, in_last, in_row, in_act, in_wt (no stall);
//             result [valid-only]: res_valid, res_row, res_data (one pulse per weight row)
// Parameters: RP_LANES, RP_PW, RP_SUM_W, RP_ACC_W, RP_RES_AW (replay_params.svh macros); the
//             latency adds RP_CELL_LATENCY (used by replay_lanes)
`include "replay_params.svh"

module replay_datapath (
    input logic clk,
    input logic rst_n,

    input logic                       in_valid,
    input logic                       in_first,
    input logic                       in_last,
    input logic [     `RP_RES_AW-1:0] in_row,
    input logic [`RP_LANES*`RP_W-1:0] in_act,
    input logic [`RP_LANES*`RP_W-1:0] in_wt,

    output logic                  res_valid,
    output logic [`RP_RES_AW-1:0] res_row,
    output logic [ `RP_ACC_W-1:0] res_data
);

  logic lanes_valid, lanes_first, lanes_last;
  logic [`RP_RES_AW-1:0] lanes_row;
  logic [`RP_LANES*`RP_PW-1:0] lanes_prod;

  replay_lanes u_lanes (
      .clk(clk),
      .rst_n(rst_n),
      .in_valid(in_valid),
      .in_first(in_first),
      .in_last(in_last),
      .in_row(in_row),
      .in_act(in_act),
      .in_wt(in_wt),
      .out_valid(lanes_valid),
      .out_first(lanes_first),
      .out_last(lanes_last),
      .out_row(lanes_row),
      .out_prod(lanes_prod)
  );

  replay_reduce u_reduce (
      .clk(clk),
      .rst_n(rst_n),
      .in_valid(lanes_valid),
      .in_first(lanes_first),
      .in_last(lanes_last),
      .in_row(lanes_row),
      .in_prod(lanes_prod),
      .res_valid(res_valid),
      .res_row(res_row),
      .res_data(res_data)
  );

endmodule : replay_datapath
