// Module:     l4_tcoll
// Function:   The row collector as a task of its own: l4_coll behind the broadcast's
//             words: a run's descriptor goes to the collector; an end-of-call word is
//             taken once every run before it has answered its done word, and ends the
//             call (one call a start).
// Golden:     model/l4c.py::tcoll
// Latency:    as l4_coll, and one cycle for the input FIFO of the broadcast's words
// Interfaces: call [req/resp]: start -> done (a kernel call: to its end-of-call word);
//             run [stream]: r_valid, r_ready, r_void, r_code, r_end (from the broadcast: a
//               run's descriptor, or with r_end the call's end);
//             lanes [stream x NP]: l_valid, l_ready, l_data, l_last (port k at bit k
//               and at [k*OUT_W +: OUT_W]);
//             out [stream]: o_valid, o_ready, o_data, o_last (S11);
//             done word [stream]: d_valid, d_ready, d_status, d_rows (to the decoder)
// Parameters: NP, OUT_W, ST_W, RCNT_W, RUNQ_W

`include "params.svh"

module l4_tcoll (
    input logic clk,
    input logic rst_n,

    input  logic start,
    output logic done,

    input  logic             r_valid,
    output logic             r_ready,
    input  logic             r_void,
    input  logic [`ST_W-1:0] r_code,
    input  logic             r_end,

    input  logic [       `NP-1:0] l_valid,
    output logic [       `NP-1:0] l_ready,
    input  logic [`NP*`OUT_W-1:0] l_data,
    input  logic [       `NP-1:0] l_last,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last,

    output logic               d_valid,
    input  logic               d_ready,
    output logic [  `ST_W-1:0] d_status,
    output logic [`RCNT_W-1:0] d_rows
);

  logic cr_valid, cr_ready, idle, run_take, run_ans, end_take, runs_some;
  logic ri_valid, ri_ready, end_in, rf_valid, rf_ready, rf_void, rf_end;
  logic [`ST_W-1:0] rf_code;
  logic [1:0] rf_count;  // $clog2(DEPTH + 1) bits at DEPTH 2, not used
  logic unused_rf;
  assign unused_rf = &{1'b0, rf_count};
  logic open_q;  // the call's end-of-call word has not entered yet
  logic [`NP-1:0] li_valid, li_ready, l_some, l_end;
  logic run_q;  // a call is running (from start to its end-of-call word)
  logic done_q;

  // words are taken only while a call runs; an end-of-call word waits until every run
  // before it has answered (its S11 frame has then left too: l4_coll's order)
  // the broadcast's words through a two-word FIFO: r_ready is a register (the word's
  // end flag chose between two readies, an input port to an output port in one cycle:
  // -0.455 ns with the ports timed); the stream is closed once the call's end-of-call
  // word has entered, so nothing of the next call is read before its start
  assign ri_valid = r_valid && open_q;
  assign r_ready  = ri_ready && open_q;
  assign end_in   = ri_valid && ri_ready && r_end;

  asp_fifo #(
      .WIDTH(`ST_W + 2),
      .DEPTH(2)
  ) u_rin (
      .clk,
      .rst_n,
      .push_valid(ri_valid),
      .push_ready(ri_ready),
      .push_data ({r_end, r_void, r_code}),
      .pop_valid (rf_valid),
      .pop_ready (rf_ready),
      .pop_data  ({rf_end, rf_void, rf_code}),
      .count     (rf_count)
  );

  assign cr_valid = rf_valid && run_q && !rf_end;
  assign idle = !runs_some;
  always_comb begin
    rf_ready = cr_ready;
    if (rf_end) rf_ready = idle;
    if (!run_q) rf_ready = 1'b0;
  end
  assign run_take = cr_valid && cr_ready;
  assign run_ans = d_valid && d_ready;
  assign end_take = rf_valid && run_q && rf_end && idle;
  assign done = done_q;

  l4_owed u_runs (
      .clk,
      .rst_n,
      .inc (run_take),
      .dec (run_ans),
      .some(runs_some)
  );

  // a lane's row is let in only for a run passed on (a frame per run and lane), so
  // nothing of the next call is read before its start
  for (genvar k = 0; k < `NP; k++) begin : g_in
    assign li_valid[k] = l_valid[k] && l_some[k];
    assign l_ready[k]  = li_ready[k] && l_some[k];
    assign l_end[k]    = li_valid[k] && li_ready[k] && l_last[k];
    l4_owed u_lfr (
        .clk,
        .rst_n,
        .inc (run_take),
        .dec (l_end[k]),
        .some(l_some[k])
    );
  end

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

  l4_coll u_coll (
      .clk,
      .rst_n,
      .r_valid(cr_valid),
      .r_ready(cr_ready),
      .r_void (rf_void),
      .r_code (rf_code),
      .l_valid(li_valid),
      .l_ready(li_ready),
      .l_data,
      .l_last,
      .o_valid,
      .o_ready,
      .o_data,
      .o_last,
      .d_valid,
      .d_ready,
      .d_status,
      .d_rows
  );

endmodule : l4_tcoll
