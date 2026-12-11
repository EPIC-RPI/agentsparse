// Module:     l4_tlane
// Function:   One lane group as a task of its own: l4_lane behind the broadcast's tagged
//             stream: an activation word goes to the group's x port, a run word is the
//             group's go and carries the run's configuration (port, layer, rows); one
//             call a start, done at an end-of-call word, which is taken once every run
//             before it has written its last row.
// Golden:     model/l4c.py::lane_words
// Latency:    as l4_lane, and one cycle for the input FIFO
// Interfaces: call [req/resp]: start -> done (a kernel call: to its end-of-call word);
//             lx [stream]: lx_valid, lx_ready, lx_data, lx_last (from the broadcast);
//             w [stream]: w_valid, w_ready, w_data, w_last (the group's weight stream, S10);
//             o [stream]: o_valid, o_ready, o_data, o_last (S11a)
// Parameters: NP, BEAT_W, LX_W, OUT_W, ST_W, PORT_W, LAYER_W, ROWS_W, RUNQ_W

`include "params.svh"

module l4_tlane (
    input logic clk,
    input logic rst_n,

    input  logic start,
    output logic done,

    input  logic             lx_valid,
    output logic             lx_ready,
    input  logic [`LX_W-1:0] lx_data,
    input  logic             lx_last,

    input  logic               w_valid,
    output logic               w_ready,
    input  logic [`BEAT_W-1:0] w_data,
    input  logic               w_last,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last
);

  // a run word (l4_tdec, l4_tfork): [0] void, [ST_W:1] code, layer, rows, port
  localparam int unsigned LAYER_LSB = 1 + `ST_W;
  localparam int unsigned ROWS_LSB = LAYER_LSB + `LAYER_W;
  localparam int unsigned PORT_LSB = ROWS_LSB + `ROWS_W;

  logic is_run, is_tag, is_end, go_ready, x_ready, go_valid, x_valid;
  logic idle, go_take, run_out, end_take, runs_some, w_some, w_end, end_in;
  logic li_valid, li_ready, wi_valid, wi_ready;
  logic run_q;  // a call is running (from start to its end-of-call word)
  logic open_q;  // the call's end-of-call word has not entered yet
  logic done_q;
  logic lf_valid, lf_ready, lf_last;  // the tagged stream after its FIFO
  logic [`LX_W-1:0] lf_data;
  logic [1:0] lf_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
  logic unused_lf;
  assign unused_lf = &{1'b0, lf_count};

  // the input through a two-word FIFO: lx_ready is a register (the word's tag chose
  // between two readies, an input port to an output port in the same cycle)
  asp_fifo #(
      .WIDTH(`LX_W + 1),
      .DEPTH(2)
  ) u_lin (
      .clk,
      .rst_n,
      .push_valid(li_valid),
      .push_ready(li_ready),
      .push_data ({lx_last, lx_data}),
      .pop_valid (lf_valid),
      .pop_ready (lf_ready),
      .pop_data  ({lf_last, lf_data}),
      .count     (lf_count)
  );

  // words are taken only while a call runs; the end-of-call word is not the group's: it
  // is taken when no run is outstanding (every go so far has had its frame's last row
  // taken at o), and ends the call
  assign is_tag = lf_data[`BEAT_W];
  assign is_end = is_tag && lf_data[`BEAT_W-1];
  assign is_run = is_tag && !is_end;
  assign go_valid = lf_valid && run_q && is_run;
  assign x_valid = lf_valid && run_q && !is_tag;
  assign idle = !runs_some;
  always_comb begin
    lf_ready = x_ready;
    if (is_end) lf_ready = idle;
    else if (is_run) lf_ready = go_ready;
    if (!run_q) lf_ready = 1'b0;
  end
  assign go_take = go_valid && go_ready;
  assign run_out = o_valid && o_ready && o_last;
  assign end_take = lf_valid && run_q && is_end && idle;
  assign done = done_q;

  // a call takes its own words only: the tagged stream is closed once the call's
  // end-of-call word has entered, and a weight beat is let in only for a run commanded
  // (a frame per go), so nothing of the next call is read before its start
  assign li_valid = lx_valid && open_q;
  assign lx_ready = li_ready && open_q;
  assign end_in = li_valid && li_ready && lx_data[`BEAT_W] && lx_data[`BEAT_W-1];
  assign wi_valid = w_valid && w_some;
  assign w_ready = wi_ready && w_some;
  assign w_end = wi_valid && wi_ready && w_last;

  l4_owed u_runs (
      .clk,
      .rst_n,
      .inc (go_take),
      .dec (run_out),
      .some(runs_some)
  );

  l4_owed u_wfr (
      .clk,
      .rst_n,
      .inc (go_take),
      .dec (w_end),
      .some(w_some)
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q  <= 1'b0;
      open_q <= 1'b0;
      done_q <= 1'b0;
    end else begin
      done_q <= end_take;
      if (end_take) run_q <= 1'b0;
      else if (start) run_q <= 1'b1;
      if (end_in) open_q <= 1'b0;
      else if (start) open_q <= 1'b1;
    end
  end

  logic unused_lx;  // the run's void flag and code are the collector's
  assign unused_lx = &{1'b0, lf_data[`ST_W:0]};

  l4_lane u_lane (
      .clk,
      .rst_n,
      .cfg_port   (lf_data[PORT_LSB+:`PORT_W]),
      .cfg_nports (`PORT_W'(`NP)),
      .cfg_layer  (lf_data[LAYER_LSB+:`LAYER_W]),
      .cfg_rows   (lf_data[ROWS_LSB+:`ROWS_W]),
      .cfg_rows_en(1'b1),
      .go_valid,
      .go_ready,
      .x_valid,
      .x_ready,
      .x_data     (lf_data[`BEAT_W-1:0]),
      .x_last     (lf_last),
      .w_valid    (wi_valid),
      .w_ready    (wi_ready),
      .w_data,
      .w_last,
      .o_valid,
      .o_ready,
      .o_data,
      .o_last
  );

endmodule : l4_tlane
