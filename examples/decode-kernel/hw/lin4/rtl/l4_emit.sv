// Module:     l4_emit
// Function:   The row words' output queue: a row's metadata (row, e, matrix, flags) is
//             queued at its header, joined with the row's sum when the sum arrives into
//             the row word (contract 3.2, CHOSEN IN U1, U3), and queued for the output.
// Golden:     model/l4.py::row_word
// Latency:    1 cycle from r_valid to o_valid (the output FIFO's)
// Interfaces: header [pulse]: hdr_take (a row's header is taken this cycle);
//             header fields [level]: hdr_word, hdr_err, x_err (read with hdr_take);
//             row [valid-only]: r_valid, r_acc, r_frm, r_end, r_cnt;
//             o [stream]: o_valid, o_ready, o_data, o_last;
//             retire [pulse]: o_pop (a row word handed on)
// Parameters: BEAT_W, ACC_W, OUT_W, ROWQ, ROWW, META_W

`include "params.svh"

module l4_emit #(
    parameter int unsigned BEAT_W = `BEAT_W,  // header word bits
    parameter int unsigned ACC_W  = `ACC_W,   // row sum bits
    parameter int unsigned OUT_W  = `OUT_W,   // output word bits
    parameter int unsigned ROWQ   = `ROWQ,    // rows queued at most
    parameter int unsigned ROWW   = `ROWW,    // bits of the row word in use
    parameter int unsigned META_W = `META_W   // bits of a row's metadata
) (
    input logic clk,
    input logic rst_n,

    input logic              hdr_take,
    input logic [BEAT_W-1:0] hdr_word,
    input logic              hdr_err,
    input logic              x_err,

    input logic                    r_valid,
    input logic signed [ACC_W-1:0] r_acc,
    input logic                    r_frm,
    input logic                    r_end,
    input logic                    r_cnt,

    output logic             o_valid,
    input  logic             o_ready,
    output logic [OUT_W-1:0] o_data,
    output logic             o_last,
    output logic             o_pop
);

  // the weight row header (decode-kernel contract 3.3) and the row word (3.2)
  localparam int unsigned HDR_ROW_W = 32;  // [31:0] row
  localparam int unsigned HDR_E_LSB = 32;  // [39:32] e, [47:40] matrix: 16 bits
  localparam int unsigned HDR_EM_W = 16;
  localparam int unsigned HDR_PAD = 56;  // [56] pad, [57] head
  localparam int unsigned ACC_FIELD_W = 48;  // [47:0] acc of the row word
  localparam int unsigned CW = $clog2(ROWQ + 1);  // FIFO count bits

  logic [META_W-1:0] meta_in, meta;  // {x_err, hdr_err, head, pad, row, matrix, e}
  logic signed [ACC_FIELD_W-1:0] acc48;
  logic [ROWW-1:0] word, o_word;
  logic [CW-1:0] mcount_unused, ocount_unused;
  logic mready_unused, mvalid_unused, oready_unused;

  assign meta_in = {
    x_err, hdr_err, hdr_word[HDR_PAD+:2], hdr_word[HDR_ROW_W-1:0], hdr_word[HDR_E_LSB+:HDR_EM_W]
  };

  asp_fifo #(
      .WIDTH(META_W),
      .DEPTH(ROWQ)
  ) u_meta (
      .clk,
      .rst_n,
      .push_valid(hdr_take),
      .push_ready(mready_unused),
      .push_data (meta_in),
      .pop_valid (mvalid_unused),
      .pop_ready (r_valid),
      .pop_data  (meta),
      .count     (mcount_unused)
  );

  // the row word, bit 0 last: {cnt_err, x_err, frm_err, hdr_err, head, pad, row, matrix,
  // e, acc}
  assign acc48 = ACC_FIELD_W'(r_acc);
  assign word  = {r_cnt, meta[META_W-1], r_frm, meta[META_W-2:0], acc48};

  asp_fifo #(
      .WIDTH(ROWW + 1),
      .DEPTH(ROWQ)
  ) u_out (
      .clk,
      .rst_n,
      .push_valid(r_valid),
      .push_ready(oready_unused),
      .push_data ({r_end, word}),
      .pop_valid (o_valid),
      .pop_ready (o_ready),
      .pop_data  ({o_last, o_word}),
      .count     (ocount_unused)
  );

  assign o_data = {{(OUT_W - ROWW) {1'b0}}, o_word};
  logic unused_hdr;  // the header's other fields are not queued (layer, magic, m_row)
  assign unused_hdr = &{1'b0, hdr_word};
  assign o_pop = o_valid && o_ready;

endmodule : l4_emit
