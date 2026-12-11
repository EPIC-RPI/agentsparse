// Module:     l4_tfork
// Function:   The broadcast as a task of its own: every word of the decoder's tagged
//             stream to each of the NP lane groups (a run word with the group's port
//             index written into it), and each run word's void flag and code, and each
//             end-of-call word, to the collector (the library's stream_fork: each output
//             takes the word once); one call a start, done when an end-of-call word has
//             been taken by every output.
// Golden:     model/l4c.py::tfork
// Latency:    1 cycle from q to the outputs (the input FIFO); a word leaves the FIFO
//             when every output has taken it
// Interfaces: call [req/resp]: start -> done (a kernel call: to its end-of-call word);
//             q [stream]: q_valid, q_ready, q_data, q_last (from the decoder);
//             lanes [stream x NP]: lx_valid, lx_ready, lx_data, lx_last (group k at bit
//               k and at [k*LX_W +: LX_W]);
//             run [stream]: cr_valid, cr_ready, cr_void, cr_code, cr_end (to the
//               collector: a run's descriptor, or with cr_end the call's end)
// Parameters: NP, BEAT_W, LX_W, ST_W, PORT_W, LAYER_W, ROWS_W

`include "params.svh"

module l4_tfork (
    input logic clk,
    input logic rst_n,

    input  logic start,
    output logic done,

    input  logic             q_valid,
    output logic             q_ready,
    input  logic [`LX_W-1:0] q_data,
    input  logic             q_last,

    output logic [      `NP-1:0] lx_valid,
    input  logic [      `NP-1:0] lx_ready,
    output logic [`NP*`LX_W-1:0] lx_data,
    output logic [      `NP-1:0] lx_last,

    output logic             cr_valid,
    input  logic             cr_ready,
    output logic             cr_void,
    output logic [`ST_W-1:0] cr_code,
    output logic             cr_end
);

  // a run word (l4_tdec): [0] void, [ST_W:1] code, layer, rows, then the port index
  localparam int unsigned PORT_LSB = 1 + `ST_W + `LAYER_W + `ROWS_W;

  logic [`NP:0] f_valid, f_ready;
  logic is_run, is_tag, is_end, fk_valid, fk_ready, end_take;
  logic qi_valid, qi_ready, end_in;
  logic run_q;  // a call is running (from start to its end-of-call word)
  logic open_q;  // the call's end-of-call word has not entered yet
  logic done_q;
  logic qf_valid, qf_ready, qf_last;  // the tagged stream after its FIFO
  logic [`LX_W-1:0] qf_data;
  logic [1:0] qf_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
  logic unused_qf;
  assign unused_qf = &{1'b0, qf_count};

  // the input through a two-word FIFO: q_ready is a register (the fork's ready joins
  // every output's ready) and no input port reaches an output port in the same cycle
  asp_fifo #(
      .WIDTH(`LX_W + 1),
      .DEPTH(2)
  ) u_qin (
      .clk,
      .rst_n,
      .push_valid(qi_valid),
      .push_ready(qi_ready),
      .push_data ({q_last, q_data}),
      .pop_valid (qf_valid),
      .pop_ready (qf_ready),
      .pop_data  ({qf_last, qf_data}),
      .count     (qf_count)
  );
  logic rst_ni;  // the vendored fork's asynchronous reset, from a register (lint S15)

  asp_rst_bridge u_rst_bridge (
      .clk,
      .rst_n,
      .rst_ni
  );

  stream_fork #(
      .N_OUP(`NP + 1)
  ) u_fork (
      .clk_i  (clk),
      .rst_ni (rst_ni),
      .valid_i(fk_valid),
      .ready_o(fk_ready),
      .valid_o(f_valid),
      .ready_i(f_ready)
  );

  // words are taken only while a call runs; the end-of-call word ends it
  assign fk_valid = qf_valid && run_q;
  assign qf_ready = fk_ready && run_q;
  assign is_tag = qf_data[`BEAT_W];
  assign is_end = is_tag && qf_data[`BEAT_W-1];
  assign is_run = is_tag && !is_end;
  assign end_take = fk_valid && fk_ready && is_end;
  assign done = done_q;
  // a call takes its own words only: the stream is closed once the call's end-of-call
  // word has entered, so nothing of the next call is read before its start
  assign qi_valid = q_valid && open_q;
  assign q_ready = qi_ready && open_q;
  assign end_in = qi_valid && qi_ready && q_data[`BEAT_W] && q_data[`BEAT_W-1];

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

  for (genvar k = 0; k < `NP; k++) begin : g_lane
    logic [`LX_W-1:0] word;
    always_comb begin
      word = qf_data;
      if (is_run) word[PORT_LSB+:`PORT_W] = `PORT_W'(k);
    end
    assign lx_valid[k] = f_valid[k];
    assign f_ready[k] = lx_ready[k];
    assign lx_data[k*`LX_W+:`LX_W] = word;
    assign lx_last[k] = qf_last;
  end

  // the collector takes run and end-of-call words: the fork's last output passes an
  // activation word
  assign cr_valid = f_valid[`NP] && is_tag;
  assign f_ready[`NP] = cr_ready || !is_tag;
  assign cr_end = is_end;
  assign cr_void = qf_data[0];
  assign cr_code = qf_data[1+:`ST_W];

endmodule : l4_tfork
