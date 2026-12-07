// Module:     mc_front
// Function:   The request side: the front end splits user requests into transactions,
//             the request slot sees each one, the address map decodes it once, and the
//             queue holds it, with a return-buffer slot reserved, until it retires.
// Golden:     none (structural)
// Latency:    request accepted to entry waiting in the queue: 2 cycles (front end, queue)
//             plus the request slot's own latency
// Interfaces: req_valid/req_ready/req_addr/req_beats/req_tag (user requests); slot_cfg;
//             rob_tail, rob_room (return buffer); col_fire/col_idx, row_fire/row_idx,
//             done_valid/done_slot (from the engine and the back end) -> queue state;
//             alloc, alloc_bank, alloc_row, q_tag, q_last, q_reuse (the new entry)
// Parameters: ADDR_W, BEATS_W, TAG_W, TX_AW, CFG_W, QUEUE_DEPTH, QA_W, RA_W, BANK_W,
//             ROW_W, COL_W, REQ_SLOT
`include "mc_params.svh"

module mc_front (
    input logic clk,
    input logic rst_n,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MC_ADDR_W-1:0] req_addr,
    input  logic [`MC_BEATS_W-1:0] req_beats,
    input  logic [  `MC_TAG_W-1:0] req_tag,
    input  logic [  `MC_CFG_W-1:0] slot_cfg,
    input  logic [   `MC_RA_W-1:0] rob_tail,
    input  logic                   rob_room,

    input logic                col_fire,
    input logic [`MC_QA_W-1:0] col_idx,
    input logic                row_fire,
    input logic [`MC_QA_W-1:0] row_idx,
    input logic                done_valid,
    input logic [`MC_RA_W-1:0] done_slot,

    output logic [`MC_QUEUE_DEPTH-1:0]                 wait_vec,
    output logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    output logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row,
    output logic [`MC_QUEUE_DEPTH-1:0][ `MC_COL_W-1:0] e_col,
    output logic [`MC_QUEUE_DEPTH-1:0][  `MC_RA_W-1:0] e_slot,
    output logic [       `MC_QA_W-1:0]                 head,
    output logic [`MC_QUEUE_DEPTH-1:0]                 after,
    output logic [         `MC_QA_W:0]                 count,
    output logic                                       alloc,
    output logic [       `MC_QA_W-1:0]                 tail,
    output logic [     `MC_BANK_W-1:0]                 alloc_bank,
    output logic [      `MC_ROW_W-1:0]                 alloc_row,
    output logic [      `MC_TAG_W-1:0]                 q_tag,
    output logic                                       q_last,
    output logic                                       q_reuse,
    output logic                                       retire,
    output logic                                       col_first,
    output logic                                       row_first
);

  logic tx_valid, tx_ready, tx_last, q_valid, q_ready;
  logic [`MC_TX_AW-1:0] tx_addr, q_addr;
  logic [`MC_TAG_W-1:0] tx_tag;
  logic [`MC_COL_W-1:0] q_col;

  mc_split u_split (
      .clk,
      .rst_n,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .tx_valid,
      .tx_ready,
      .tx_addr,
      .tx_tag,
      .tx_last
  );

  `MC_REQ_SLOT u_req_slot (
      .clk,
      .rst_n,
      .in_valid (tx_valid),
      .in_ready (tx_ready),
      .in_addr  (tx_addr),
      .in_tag   (tx_tag),
      .in_last  (tx_last),
      .out_valid(q_valid),
      .out_ready(q_ready),
      .out_addr (q_addr),
      .out_tag  (q_tag),
      .out_last (q_last),
      .out_reuse(q_reuse),
      .cfg      (slot_cfg),
      .q_count  (count)
  );

  mc_addr_map u_map (
      .tx_addr(q_addr),
      .bank   (alloc_bank),
      .row    (alloc_row),
      .col    (q_col)
  );

  mc_queue u_queue (
      .clk,
      .rst_n,
      .in_valid(q_valid),
      .in_ready(q_ready),
      .in_bank (alloc_bank),
      .in_row  (alloc_row),
      .in_col  (q_col),
      .in_reuse(q_reuse),
      .in_slot (rob_tail),
      .room    (rob_room),
      .col_fire,
      .col_idx,
      .row_fire,
      .row_idx,
      .done_valid,
      .done_slot,
      .wait_vec,
      .e_bank,
      .e_row,
      .e_col,
      .e_slot,
      .head,
      .after,
      .count,
      .alloc,
      .tail,
      .retire,
      .col_first,
      .row_first
  );

endmodule : mc_front
