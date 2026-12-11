// Module:     l4_cout
// Function:   The engine's output frame (S11) of one run from its merged lane words:
//             padding rows dropped, flag bits stripped, last on the final real row (one
//             row held back to know it), that word marked (bit 127) when a row of the
//             run was flagged; a stub run: one marked zero word with last; then the
//             run's done word: status and real rows.
// Golden:     model/l4c.py::cout
// Latency:    1 row: a real row leaves when the next real row or the run's final word
//             arrives; one word per cycle; the done word after the frame's last
// Interfaces: merged [stream]: m_valid, m_ready, m_data, m_fin, m_stub, m_void, m_code
//               (the run's stub decision and descriptor, kept at its final word);
//             out [stream]: o_valid, o_ready, o_data, o_last;
//             done [stream]: d_valid, d_ready, d_status, d_rows
// Parameters: OUT_W, ST_W, RCNT_W

`include "params.svh"

module l4_cout #(
    parameter int unsigned OUT_W  = `OUT_W,  // lane and S11 word bits
    parameter int unsigned ST_W   = `ST_W,   // status bits
    parameter int unsigned RCNT_W = `RCNT_W  // real rows bits
) (
    input logic clk,
    input logic rst_n,

    input  logic             m_valid,
    output logic             m_ready,
    input  logic [OUT_W-1:0] m_data,
    input  logic             m_fin,
    input  logic             m_stub,
    input  logic             m_void,
    input  logic [ ST_W-1:0] m_code,

    output logic             o_valid,
    input  logic             o_ready,
    output logic [OUT_W-1:0] o_data,
    output logic             o_last,

    output logic              d_valid,
    input  logic              d_ready,
    output logic [  ST_W-1:0] d_status,
    output logic [RCNT_W-1:0] d_rows
);

  // the lane word and S11 (decode-kernel contract 3.2)
  localparam int unsigned PAD_BIT = 96;  // [96] pad
  localparam int unsigned FLAG_LSB = 98;  // [101:98] hdr_err, frm_err, x_err, cnt_err
  localparam int unsigned FLAG_W = 4;
  localparam int unsigned KEEP_W = 96;  // [95:0] acc, e, matrix, row: S11's fields
  localparam int unsigned MARK_BIT = 127;  // S11's stub mark, on a frame's last word
  localparam logic [ST_W-1:0] ST_STUB = ST_W'(8);  // a stub input or no real row
  localparam logic [ST_W-1:0] ST_ROW = ST_W'(2);  // a row or run mismatch

  typedef enum logic [1:0] {
    RUN,
    FLUSH,
    DONE
  } state_e;
  state_e state_d, state_q;

  logic is_run, is_flush, is_done, real_row, take, emit, keep, row_end;
  logic hold_q, flag_q, flag_in, stub_out, hold_set, hold_clr, mark;
  logic [OUT_W-1:0] last_word;
  logic stub_q, void_q;  // the finished run's, kept at its final word
  logic [  ST_W-1:0] code_q;
  logic [KEEP_W-1:0] row_q;
  logic [RCNT_W-1:0] rows_q;
  logic [  ST_W-1:0] status;

  assign is_run = state_q == RUN;
  assign is_flush = state_q == FLUSH;
  assign is_done = state_q == DONE;

  assign real_row = !m_stub && !m_data[PAD_BIT];
  // a real row waits while the held one cannot leave; any other word is dropped at once
  assign m_ready = is_run && (!(real_row && hold_q) || o_ready);
  assign take = m_valid && m_ready;
  assign emit = is_run && m_valid && real_row && hold_q;  // the held row leaves
  assign keep = take && real_row;
  assign row_end = take && m_fin;
  assign flag_in = |m_data[FLAG_LSB+:FLAG_W];
  assign stub_out = stub_q || !hold_q;  // in FLUSH: a stub, or no row to end it with
  assign hold_set = keep;
  assign hold_clr = is_done && d_ready;

  assign o_valid = emit || is_flush;
  // the frame's last word: the held row, or zero for a stub; marked when the frame is
  // a stub or a row of the run was flagged, so its consumer does no work with the frame
  assign mark = stub_out || flag_q;
  always_comb begin
    last_word = stub_out ? '0 : OUT_W'(row_q);
    last_word[MARK_BIT] = mark;
  end
  assign o_data = is_flush ? last_word : OUT_W'(row_q);
  assign o_last = is_flush;

  always_comb begin
    if (void_q) status = '0;
    else if (code_q != '0) status = code_q;
    else if (stub_out) status = ST_STUB;
    else if (flag_q) status = ST_ROW;
    else status = '0;
  end

  assign d_valid  = is_done;
  assign d_status = status;
  assign d_rows   = stub_out ? '0 : rows_q;

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      RUN: if (row_end) state_d = FLUSH;
      FLUSH: if (o_ready) state_d = DONE;
      DONE: if (d_ready) state_d = RUN;
      default: state_d = RUN;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= RUN;
    else state_q <= state_d;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      hold_q <= 1'b0;
      flag_q <= 1'b0;
      rows_q <= '0;
    end else if (hold_clr) begin
      hold_q <= 1'b0;
      flag_q <= 1'b0;
      rows_q <= '0;
    end else if (take) begin
      if (hold_set) hold_q <= 1'b1;
      if (flag_in) flag_q <= 1'b1;
      if (keep) rows_q <= rows_q + RCNT_W'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (keep) row_q <= m_data[KEEP_W-1:0];
    if (row_end) begin
      stub_q <= m_stub;
      void_q <= m_void;
      code_q <= m_code;
    end
  end

endmodule : l4_cout
