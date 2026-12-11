// Module:     l4_split
// Function:   The linear engine as separate tasks joined by streams, as a TAPA graph
//             would join them: the decoder (l4_tdec), the broadcast (l4_tfork), NP lane
//             groups (l4_tlane) and the collector (l4_tcoll), a two-word FIFO on every
//             stream between two tasks; every task's start held high, so each starts its
//             next call when an END has ended the one before. Same ports and same words
//             as l4_eng.
// Golden:     model/l4c.py::engine
// Latency:    as l4_eng plus one cycle a FIFO on the way (each task's input FIFO and the
//             FIFO between two tasks): five from a command's word to a lane group, one
//             from a lane's row to the collector, two for the run's descriptor and one
//             for its done word
// Interfaces: cmd [stream]: c_valid, c_ready, c_data (S1);
//             token [stream]: t_valid, t_ready, t_data (S2);
//             x [stream]: x_valid, x_ready, x_data, x_last (S8);
//             w [stream x NP]: w_valid, w_ready, w_data, w_last (the NP weight streams
//               S10: port k at bit k and at [k*BEAT_W +: BEAT_W]);
//             out [stream]: o_valid, o_ready, o_data, o_last (S11)
// Parameters: NP, TOK_W, BEAT_W, LX_W, DONE_W, OUT_W, ST_W, RCNT_W

`include "params.svh"

module l4_split (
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

  localparam int unsigned FD = 2;  // words of each FIFO between tasks
  localparam int unsigned FC = $clog2(FD + 1);  // a FIFO's count bits (not used)

  // decoder -> broadcast (q), before and after its FIFO
  logic q_valid, q_ready, q_last, qf_valid, qf_ready, qf_last;
  logic [`LX_W-1:0] q_data, qf_data;
  // broadcast -> lane groups (lx), lane groups -> collector (ln)
  logic [`NP-1:0] lx_valid, lx_ready, lx_last, lf_valid, lf_ready, lf_last;
  logic [`NP*`LX_W-1:0] lx_data, lf_data;
  logic [`NP-1:0] ln_valid, ln_ready, ln_last, nf_valid, nf_ready, nf_last;
  logic [`NP*`OUT_W-1:0] ln_data, nf_data;
  // broadcast -> collector (cr), collector -> decoder (d)
  logic cr_valid, cr_ready, cr_void, cr_end, rf_valid, rf_ready, rf_void, rf_end;
  // every task's call: started again as soon as it is done (the session's ENDs end them)
  logic dec_done, fork_done, coll_done;
  logic [`NP-1:0] lane_done;
  logic unused_done;
  assign unused_done = &{1'b0, dec_done, fork_done, coll_done, lane_done};
  logic [`ST_W-1:0] cr_code, rf_code, d_status;
  logic d_valid, d_ready, df_valid, df_ready;
  logic [`RCNT_W-1:0] d_rows;
  logic [`DONE_W-1:0] df_data;
  logic [FC-1:0] q_cnt, r_cnt, d_cnt;
  logic unused_cnt;
  assign unused_cnt = &{1'b0, q_cnt, r_cnt, d_cnt};

  l4_tdec u_dec (
      .clk,
      .rst_n,
      .start  (1'b1),
      .done   (dec_done),
      .c_valid,
      .c_ready,
      .c_data,
      .t_valid,
      .t_ready,
      .t_data,
      .x_valid,
      .x_ready,
      .x_data,
      .x_last,
      .q_valid,
      .q_ready,
      .q_data,
      .q_last,
      .d_valid(df_valid),
      .d_ready(df_ready),
      .d_data (df_data)
  );

  asp_fifo #(
      .WIDTH(`LX_W + 1),
      .DEPTH(FD)
  ) u_qf (
      .clk,
      .rst_n,
      .push_valid(q_valid),
      .push_ready(q_ready),
      .push_data ({q_last, q_data}),
      .pop_valid (qf_valid),
      .pop_ready (qf_ready),
      .pop_data  ({qf_last, qf_data}),
      .count     (q_cnt)
  );

  l4_tfork u_fork (
      .clk,
      .rst_n,
      .start  (1'b1),
      .done   (fork_done),
      .q_valid(qf_valid),
      .q_ready(qf_ready),
      .q_data (qf_data),
      .q_last (qf_last),
      .lx_valid,
      .lx_ready,
      .lx_data,
      .lx_last,
      .cr_valid,
      .cr_ready,
      .cr_void,
      .cr_code,
      .cr_end
  );

  asp_fifo #(
      .WIDTH(`ST_W + 2),
      .DEPTH(FD)
  ) u_rf (
      .clk,
      .rst_n,
      .push_valid(cr_valid),
      .push_ready(cr_ready),
      .push_data ({cr_end, cr_void, cr_code}),
      .pop_valid (rf_valid),
      .pop_ready (rf_ready),
      .pop_data  ({rf_end, rf_void, rf_code}),
      .count     (r_cnt)
  );

  for (genvar k = 0; k < `NP; k++) begin : g_lane
    logic [FC-1:0] x_cnt, n_cnt;
    logic unused_k;
    assign unused_k = &{1'b0, x_cnt, n_cnt};

    asp_fifo #(
        .WIDTH(`LX_W + 1),
        .DEPTH(FD)
    ) u_lf (
        .clk,
        .rst_n,
        .push_valid(lx_valid[k]),
        .push_ready(lx_ready[k]),
        .push_data ({lx_last[k], lx_data[k*`LX_W+:`LX_W]}),
        .pop_valid (lf_valid[k]),
        .pop_ready (lf_ready[k]),
        .pop_data  ({lf_last[k], lf_data[k*`LX_W+:`LX_W]}),
        .count     (x_cnt)
    );

    l4_tlane u_lane (
        .clk,
        .rst_n,
        .start   (1'b1),
        .done    (lane_done[k]),
        .lx_valid(lf_valid[k]),
        .lx_ready(lf_ready[k]),
        .lx_data (lf_data[k*`LX_W+:`LX_W]),
        .lx_last (lf_last[k]),
        .w_valid (w_valid[k]),
        .w_ready (w_ready[k]),
        .w_data  (w_data[k*`BEAT_W+:`BEAT_W]),
        .w_last  (w_last[k]),
        .o_valid (ln_valid[k]),
        .o_ready (ln_ready[k]),
        .o_data  (ln_data[k*`OUT_W+:`OUT_W]),
        .o_last  (ln_last[k])
    );

    asp_fifo #(
        .WIDTH(`OUT_W + 1),
        .DEPTH(FD)
    ) u_nf (
        .clk,
        .rst_n,
        .push_valid(ln_valid[k]),
        .push_ready(ln_ready[k]),
        .push_data ({ln_last[k], ln_data[k*`OUT_W+:`OUT_W]}),
        .pop_valid (nf_valid[k]),
        .pop_ready (nf_ready[k]),
        .pop_data  ({nf_last[k], nf_data[k*`OUT_W+:`OUT_W]}),
        .count     (n_cnt)
    );
  end

  l4_tcoll u_coll (
      .clk,
      .rst_n,
      .start  (1'b1),
      .done   (coll_done),
      .r_valid(rf_valid),
      .r_ready(rf_ready),
      .r_void (rf_void),
      .r_code (rf_code),
      .r_end  (rf_end),
      .l_valid(nf_valid),
      .l_ready(nf_ready),
      .l_data (nf_data),
      .l_last (nf_last),
      .o_valid,
      .o_ready,
      .o_data,
      .o_last,
      .d_valid,
      .d_ready,
      .d_status,
      .d_rows
  );

  asp_fifo #(
      .WIDTH(`DONE_W),
      .DEPTH(FD)
  ) u_df (
      .clk,
      .rst_n,
      .push_valid(d_valid),
      .push_ready(d_ready),
      .push_data ({d_rows, d_status}),
      .pop_valid (df_valid),
      .pop_ready (df_ready),
      .pop_data  (df_data),
      .count     (d_cnt)
  );

endmodule : l4_split
