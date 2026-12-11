// Module:     l4_tdec
// Function:   The command decoder as a task of its own: l4_cmd with its outputs to the
//             engine merged into one tagged stream in command order (an activation
//             word, a run word, or an end-of-call word for an END) and the collector's
//             done word packed; one call a start, done when its END's token and
//             end-of-call word have left.
// Golden:     model/l4c.py::tagged
// Latency:    as l4_cmd, and one cycle for the activation input's FIFO (the merge is
//             combinational)
// Interfaces: call [req/resp]: start -> done (a kernel call: from start to its END);
//             cmd [stream]: c_valid, c_ready, c_data (S1);
//             token [stream]: t_valid, t_ready, t_data (S2);
//             x [stream]: x_valid, x_ready, x_data, x_last (S8 from d_quant);
//             q [stream]: q_valid, q_ready, q_data, q_last (to the broadcast: bit BEAT_W
//               of q_data set on a run word, [0] void, [ST_W:1] code, then layer, rows;
//               bit BEAT_W - 1 set with it: the end-of-call word);
//             done [stream]: d_valid, d_ready, d_data (from the collector: status, rows)
// Parameters: TOK_W, BEAT_W, LX_W, DONE_W, LAYER_W, ROWS_W, ST_W, RCNT_W

`include "params.svh"

module l4_tdec (
    input logic clk,
    input logic rst_n,

    input  logic start,
    output logic done,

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

    output logic             q_valid,
    input  logic             q_ready,
    output logic [`LX_W-1:0] q_data,
    output logic             q_last,

    input  logic               d_valid,
    output logic               d_ready,
    input  logic [`DONE_W-1:0] d_data
);

  logic xg_valid, xg_last, r_valid, r_void, cfg_rows_en;
  logic xf_valid, xf_ready, xf_last;  // the activation input after its FIFO
  logic [`BEAT_W-1:0] xf_data;
  logic [1:0] xf_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
  logic unused_xf;
  assign unused_xf = &{1'b0, xf_count};

  // the activation input through a two-word FIFO: x_ready is a register and no input
  // port reaches q in the same cycle (with the ports timed such a path cannot meet
  // 300 MHz: the negative result of the first synthesis of this task)
  asp_fifo #(
      .WIDTH(`BEAT_W + 1),
      .DEPTH(2)
  ) u_xin (
      .clk,
      .rst_n,
      .push_valid(xi_valid),
      .push_ready(xi_ready),
      .push_data ({x_last, x_data}),
      .pop_valid (xf_valid),
      .pop_ready (xf_ready),
      .pop_data  ({xf_last, xf_data}),
      .count     (xf_count)
  );
  logic [`BEAT_W-1:0] xg_data;
  logic [`LAYER_W-1:0] cfg_layer;
  logic [`ROWS_W-1:0] cfg_rows;
  logic [`ST_W-1:0] r_code;
  logic [`LX_W-1:0] run_word;
  localparam int unsigned OP_W = 8;  // S1 [7:0] opcode
  localparam logic [OP_W-1:0] OP_END = 8'hFF;
  localparam logic [OP_W-1:0] OP_LOADX = 8'h01;
  logic ld_take, xi_valid, xi_ready, x_some, x_end;
  // the end-of-call word: the tag and bit BEAT_W - 1
  localparam logic [`LX_W-1:0] END_WORD = `LX_W'({2'b11, {(`BEAT_W - 1) {1'b0}}});
  logic ci_valid, ci_ready, open, end_take, eoc_sent, tok_sent;
  logic run_q;  // a call is running (from start to done)
  logic fin_q;  // the call's END has been taken
  logic eoc_q;  // its end-of-call word is owed on q
  logic tok_q;  // END's token is owed

  l4_cmd u_cmd (
      .clk,
      .rst_n,
      .c_valid (ci_valid),
      .c_ready (ci_ready),
      .c_data,
      .t_valid,
      .t_ready,
      .t_data,
      .x_valid (xf_valid),
      .x_ready (xf_ready),
      .x_data  (xf_data),
      .x_last  (xf_last),
      .xg_valid,
      .xg_ready(q_ready),
      .xg_data,
      .xg_last,
      .cfg_layer,
      .cfg_rows,
      .cfg_rows_en,
      .r_valid,
      .r_ready (q_ready),
      .r_void,
      .r_code,
      .d_valid,
      .d_ready,
      .d_status(d_data[`ST_W-1:0]),
      .d_rows  (d_data[`ST_W+:`RCNT_W])
  );

  logic unused_en;  // a run word is sent with its RUN, whose rows are always given
  assign unused_en = &{1'b0, cfg_rows_en};

  // the decoder offers an activation word or a run, never both (its states LOAD and
  // XSTUB against ISSUE), so the two share the stream in command order
  assign run_word = `LX_W'({1'b1, `BEAT_W'({cfg_rows, cfg_layer, r_code, r_void})});
  // an END ends the call: its end-of-call word goes out on q (the decoder itself sends
  // nothing for an END), no further command is taken, and the task is done when that
  // word and END's token have both been taken
  assign c_ready = ci_ready && open;
  assign ci_valid = c_valid && open;
  assign open = run_q && !fin_q;
  assign end_take = ci_valid && ci_ready && (c_data[OP_W-1:0] == OP_END);
  assign eoc_sent = eoc_q && q_ready;
  assign tok_sent = tok_q && t_valid && t_ready;
  assign done = fin_q && !eoc_q && !tok_q;

  // an activation word is let in only for a LOADX taken (a frame per LOADX), so nothing
  // of the next call is read before its start
  assign ld_take = ci_valid && ci_ready && (c_data[OP_W-1:0] == OP_LOADX);
  assign xi_valid = x_valid && x_some;
  assign x_ready = xi_ready && x_some;
  assign x_end = xi_valid && xi_ready && x_last;

  l4_owed u_xfr (
      .clk,
      .rst_n,
      .inc (ld_take),
      .dec (x_end),
      .some(x_some)
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      run_q <= 1'b0;
      fin_q <= 1'b0;
      eoc_q <= 1'b0;
      tok_q <= 1'b0;
    end else begin
      if (done) run_q <= 1'b0;
      else if (start) run_q <= 1'b1;
      if (end_take) fin_q <= 1'b1;
      else if (done) fin_q <= 1'b0;
      if (end_take) eoc_q <= 1'b1;
      else if (eoc_sent) eoc_q <= 1'b0;
      if (end_take) tok_q <= 1'b1;
      else if (tok_sent) tok_q <= 1'b0;
    end
  end

  assign q_valid = xg_valid || r_valid || eoc_q;
  always_comb begin
    q_data = `LX_W'(xg_data);
    if (eoc_q) q_data = END_WORD;
    else if (r_valid) q_data = run_word;
  end
  assign q_last = r_valid || xg_last || eoc_q;

endmodule : l4_tdec
