// Module:     l4_lin
// Function:   The linear engine without its command decoder: the activation stream
//             broadcast (the library's stream_fork, a two-word FIFO to each group) to NP
//             lane groups (l4_lane, group k on weight stream k, cfg_port = k, cfg_nports =
//             NP) and the row collector (l4_coll) merging their row words into S11 with
//             one done word a run.
// Golden:     model/l4c.py::lin4_run
// Latency:    as l4_lane, then l4_coll: 3 + SB_DLY + 5 cycles and one held row from a
//             row's last weight beat to its S11 word
// Interfaces: config [static]: cfg_layer, cfg_rows, cfg_rows_en (each run's, held until
//               every group has loaded its vector);
//             x [stream]: x_valid, x_ready, x_data, x_last (S8);
//             w [stream x NP]: w_valid, w_ready, w_data, w_last (the NP weight streams
//               S10: port k at bit k and at [k*BEAT_W +: BEAT_W]);
//             run [stream]: r_valid, r_ready, r_void, r_code (one a RUN: each group's go
//               and the collector's descriptor, a stream_fork;
//               r_void and r_code are held with r_valid until taken);
//             out [stream]: o_valid, o_ready, o_data, o_last (S11);
//             done [stream]: d_valid, d_ready, d_status, d_rows
// Parameters: NP, BEAT_W, OUT_W, LAYER_W, ROWS_W, PORT_W, ST_W, RCNT_W

`include "params.svh"

module l4_lin (
    input logic clk,
    input logic rst_n,

    input logic [`LAYER_W-1:0] cfg_layer,
    input logic [ `ROWS_W-1:0] cfg_rows,
    input logic                cfg_rows_en,

    input  logic               x_valid,
    output logic               x_ready,
    input  logic [`BEAT_W-1:0] x_data,
    input  logic               x_last,

    input  logic [        `NP-1:0] w_valid,
    output logic [        `NP-1:0] w_ready,
    input  logic [`NP*`BEAT_W-1:0] w_data,
    input  logic [        `NP-1:0] w_last,

    input  logic             r_valid,
    output logic             r_ready,
    input  logic             r_void,
    input  logic [`ST_W-1:0] r_code,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last,

    output logic               d_valid,
    input  logic               d_ready,
    output logic [  `ST_W-1:0] d_status,
    output logic [`RCNT_W-1:0] d_rows
);

  logic [`NP:0] go_valid, go_ready;  // the run descriptor to every group's go and the collector
  logic [`NP-1:0] fx_valid, fx_ready, ln_valid, ln_ready, ln_last;
  logic [`NP-1:0] lx_valid, lx_ready, lx_last;  // each group's vector after its FIFO
  logic [`NP*`BEAT_W-1:0] lx_data;
  logic [`NP*`OUT_W-1:0] ln_data;

  logic rst_ni;  // the vendored forks' asynchronous reset, from a register (lint S15)

  asp_rst_bridge u_rst_bridge (
      .clk,
      .rst_n,
      .rst_ni
  );

  // each RUN's descriptor: a go to every lane group (its run starts once its vector is
  // loaded; the configuration is read then) and the descriptor to the collector
  stream_fork #(
      .N_OUP(`NP + 1)
  ) u_run (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(r_valid),
      .ready_o(r_ready),
      .valid_o(go_valid),
      .ready_i(go_ready)
  );

  // the activation stream broadcast to the groups: one valid, the readies joined (K 2.2)
  stream_fork #(
      .N_OUP(`NP)
  ) u_fork (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(x_valid),
      .ready_o(x_ready),
      .valid_o(fx_valid),
      .ready_i(fx_ready)
  );

  for (genvar k = 0; k < `NP; k++) begin : g_lane
    // the group's vector through a two-word FIFO: its push_ready is a register, so the
    // broadcast's ready joins NP registers and no group's load state reaches x_ready in
    // the same cycle (the engine's widest path: a review)
    logic [1:0] xf_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
    logic unused_xf_count;
    assign unused_xf_count = &{1'b0, xf_count};
    asp_fifo #(
        .WIDTH(`BEAT_W + 1),
        .DEPTH(2)
    ) u_xf (
        .clk,
        .rst_n,
        .push_valid(fx_valid[k]),
        .push_ready(fx_ready[k]),
        .push_data ({x_last, x_data}),
        .pop_valid (lx_valid[k]),
        .pop_ready (lx_ready[k]),
        .pop_data  ({lx_last[k], lx_data[k*`BEAT_W+:`BEAT_W]}),
        .count     (xf_count)
    );

    l4_lane u_lane (
        .clk,
        .rst_n,
        .cfg_port  (`PORT_W'(k)),
        .cfg_nports(`PORT_W'(`NP)),
        .cfg_layer,
        .cfg_rows,
        .cfg_rows_en,
        .go_valid  (go_valid[k]),
        .go_ready  (go_ready[k]),
        .x_valid   (lx_valid[k]),
        .x_ready   (lx_ready[k]),
        .x_data    (lx_data[k*`BEAT_W+:`BEAT_W]),
        .x_last    (lx_last[k]),
        .w_valid   (w_valid[k]),
        .w_ready   (w_ready[k]),
        .w_data    (w_data[k*`BEAT_W+:`BEAT_W]),
        .w_last    (w_last[k]),
        .o_valid   (ln_valid[k]),
        .o_ready   (ln_ready[k]),
        .o_data    (ln_data[k*`OUT_W+:`OUT_W]),
        .o_last    (ln_last[k])
    );
  end

  l4_coll u_coll (
      .clk,
      .rst_n,
      .r_valid(go_valid[`NP]),
      .r_ready(go_ready[`NP]),
      .r_void (r_void),
      .r_code (r_code),
      .l_valid(ln_valid),
      .l_ready(ln_ready),
      .l_data (ln_data),
      .l_last (ln_last),
      .o_valid,
      .o_ready,
      .o_data,
      .o_last,
      .d_valid,
      .d_ready,
      .d_status,
      .d_rows
  );

endmodule : l4_lin
