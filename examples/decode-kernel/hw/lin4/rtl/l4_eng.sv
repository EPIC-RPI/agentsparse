// Module:     l4_eng
// Function:   The linear engine as the kernel sees it (contract 1.2, 2.3): the command
//             decoder (l4_cmd) and the engine (l4_lin: the xq broadcast, NP lane groups,
//             the row collector); commands in, tokens out, no scalars, every stream
//             framed by last, nothing held between commands.
// Golden:     model/l4c.py::engine
// Latency:    as l4_cmd and l4_lin
// Interfaces: cmd [stream]: c_valid, c_ready, c_data (S1);
//             token [stream]: t_valid, t_ready, t_data (S2);
//             x [stream]: x_valid, x_ready, x_data, x_last (S8);
//             w [stream x NP]: w_valid, w_ready, w_data, w_last (the NP weight streams
//               S10: port k at bit k and at [k*BEAT_W +: BEAT_W]);
//             out [stream]: o_valid, o_ready, o_data, o_last (S11)
// Parameters: NP, TOK_W, BEAT_W, OUT_W, LAYER_W, ROWS_W, ST_W, RCNT_W

`include "params.svh"

module l4_eng (
    input logic clk,
    input logic rst_n,

    input  logic              c_valid,
    output logic              c_ready,
    input  logic [`TOK_W-1:0] c_data,

    output logic              t_valid,
    input  logic              t_ready,
    output logic [`TOK_W-1:0] t_data,

    input  logic               x_valid,
    output logic               x_ready,
    input  logic [`BEAT_W-1:0] x_data,
    input  logic               x_last,

    input  logic [        `NP-1:0] w_valid,
    output logic [        `NP-1:0] w_ready,
    input  logic [`NP*`BEAT_W-1:0] w_data,
    input  logic [        `NP-1:0] w_last,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last
);

  logic xg_valid, xg_ready, xg_last, cfg_rows_en, r_valid, r_ready, r_void, d_valid, d_ready;
  logic [`BEAT_W-1:0] xg_data, xr_data;
  logic xr_valid, xr_ready, xr_last;  // the activation input after its FIFO
  logic [1:0] xin_count;  // $clog2(DEPTH + 1) bits at DEPTH 2
  logic [`LAYER_W-1:0] cfg_layer;
  logic [`ROWS_W-1:0] cfg_rows;
  logic [`ST_W-1:0] r_code, d_status;
  logic [`RCNT_W-1:0] d_rows;

  // the activation input through a two-word FIFO: x_ready is a register (a register
  // slice's ready carried the broadcast's ready, the join of every lane group, to the
  // port: record d478d2 at NP = 2, and NP times wider at the kernel's size)
  asp_fifo #(
      .WIDTH(`BEAT_W + 1),
      .DEPTH(2)
  ) u_xin (
      .clk,
      .rst_n,
      .push_valid(x_valid),
      .push_ready(x_ready),
      .push_data ({x_last, x_data}),
      .pop_valid (xr_valid),
      .pop_ready (xr_ready),
      .pop_data  ({xr_last, xr_data}),
      .count     (xin_count)
  );

  logic unused_xin;  // the input FIFO's fill level is not used
  assign unused_xin = &{1'b0, xin_count};

  l4_cmd u_cmd (
      .clk,
      .rst_n,
      .c_valid,
      .c_ready,
      .c_data,
      .t_valid,
      .t_ready,
      .t_data,
      .x_valid(xr_valid),
      .x_ready(xr_ready),
      .x_data (xr_data),
      .x_last (xr_last),
      .xg_valid,
      .xg_ready,
      .xg_data,
      .xg_last,
      .cfg_layer,
      .cfg_rows,
      .cfg_rows_en,
      .r_valid,
      .r_ready,
      .r_void,
      .r_code,
      .d_valid,
      .d_ready,
      .d_status,
      .d_rows
  );

  l4_lin u_lin (
      .clk,
      .rst_n,
      .cfg_layer,
      .cfg_rows,
      .cfg_rows_en,
      .x_valid(xg_valid),
      .x_ready(xg_ready),
      .x_data (xg_data),
      .x_last (xg_last),
      .w_valid,
      .w_ready,
      .w_data,
      .w_last,
      .r_valid,
      .r_ready,
      .r_void,
      .r_code,
      .o_valid,
      .o_ready,
      .o_data,
      .o_last,
      .d_valid,
      .d_ready,
      .d_status,
      .d_rows
  );

endmodule : l4_eng
