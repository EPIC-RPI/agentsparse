// Module:     l4_unit
// Function:   The lane group in the stream harness: l4_demux splits each input frame
//             into the activation frame and the weight frame (CHOSEN IN U1, U2), l4_lane
//             computes the rows; a register slice takes the input stream; cfg_user holds
//             {cfg_rows_en, cfg_rows, cfg_layer, cfg_nports, cfg_port}.
// Golden:     model/l4_unit.py::run
// Latency:    2 + SB_DLY + 5 cycles from a row's last weight beat to its out_valid (13
//             at LANE_PIPE = 2); one input word per cycle while at most ROWQ rows are in
//             flight
// Interfaces: config [static]: cfg_user (the run's configuration, held for a frame);
//             in [stream]: in_valid, in_ready, in_data, in_last (activation words, then
//               weight beats);
//             out [stream]: out_valid, out_ready, out_data, out_last (one row word a row)
// Parameters: IN_W, OUT_W, CFG_W, BEAT_W, PORT_W, LAYER_W, ROWS_W, SB_DLY

`include "params.svh"
`include "st_params.svh"

module l4_unit (
    input logic clk,
    input logic rst_n,

    input logic [`ST_CFG_W-1:0] cfg_user,

    input  logic                in_valid,
    output logic                in_ready,
    input  logic [`ST_IN_W-1:0] in_data,
    input  logic                in_last,

    output logic                 out_valid,
    input  logic                 out_ready,
    output logic [`ST_OUT_W-1:0] out_data,
    output logic                 out_last
);

  localparam int unsigned PW = `PORT_W;  // cfg_user: port, nports
  localparam int unsigned LW = `LAYER_W;  // layer
  localparam int unsigned RW = `ROWS_W;  // rows; then rows_en
  localparam int unsigned RLSB = 2 * PW + LW;  // where the rows field starts

  logic x_valid, x_ready, x_last, w_valid, w_ready, w_last;
  logic s_valid, s_ready, s_last;
  logic [`BEAT_W-1:0] x_data, w_data, s_data;

  l4_rslice u_in (
      .clk,
      .rst_n,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .out_valid(s_valid),
      .out_ready(s_ready),
      .out_data (s_data),
      .out_last (s_last)
  );

  l4_demux u_demux (
      .clk,
      .rst_n,
      .in_valid(s_valid),
      .in_ready(s_ready),
      .in_data (s_data),
      .in_last (s_last),
      .x_valid,
      .x_ready,
      .x_data,
      .x_last,
      .w_valid,
      .w_ready,
      .w_data,
      .w_last
  );

  logic go_unused;  // the harness frame is its own command: no go to wait for

  l4_lane u_lane (
      .clk,
      .rst_n,
      .cfg_port   (cfg_user[PW-1:0]),
      .cfg_nports (cfg_user[2*PW-1:PW]),
      .cfg_layer  (cfg_user[RLSB-1:2*PW]),
      .cfg_rows   (cfg_user[RLSB+RW-1:RLSB]),
      .cfg_rows_en(cfg_user[RLSB+RW]),
      .go_valid   (1'b1),                      // a run starts when its vector is loaded (U4)
      .go_ready   (go_unused),
      .x_valid,
      .x_ready,
      .x_data,
      .x_last,
      .w_valid,
      .w_ready,
      .w_data,
      .w_last,
      .o_valid    (out_valid),
      .o_ready    (out_ready),
      .o_data     (out_data),
      .o_last     (out_last)
  );

  logic unused_cfg;  // cfg_user bits above rows_en
  assign unused_cfg = &{1'b0, cfg_user, go_unused};

endmodule : l4_unit
