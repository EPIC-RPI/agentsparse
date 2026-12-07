// Module:     mc_top
// Function:   A model memory controller for one DRAM channel (ours, not a vendor's):
//             the request side (front end, request slot, queue), the command pipeline
//             (stage P picks next cycle's commands on predicted timing, stage I issues
//             them) and the read side (read tracking, read-data slot, return buffer). The
//             harness's counters (mc_counters) observe it from outside, through cmd_ev.
// Golden:     none (structural)
// Latency:    request accepted to its first command 3 cycles (front end, queue, pick);
//             RD to its response beat CL + BL (the DRAM) + 5 (done, retire, return path)
//             + the read slot's latency, when the request is the oldest
// Interfaces: req_valid/req_ready/req_addr/req_beats/req_tag (memory-path requests in);
//             rsp_valid/rsp_ready/rsp_data/rsp_tag/rsp_last (responses out); slot_cfg
//             (both slots, static per job); row_valid/row_cmd/row_bank/row_addr and
//             col_valid/col_bank/col_addr (DRAM command buses); dram_valid/dram_data (DRAM
//             read data, no back-pressure) -> cmd_ev, col_first, row_first, occ (events
//             for the counters); lost (a read beat arrived with no RD outstanding: a
//             testbench error)
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, CFG_W, QUEUE_DEPTH, QA_W, RA_W, BANK_W,
//             ROW_W, COL_W, ROW_CMD_W, EV_N, EV_RD, EV_ROW
//
// Module map and the design source of each module: walkthrough.md.
`include "mc_params.svh"

module mc_top (
    input logic clk,
    input logic rst_n,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MC_ADDR_W-1:0] req_addr,
    input  logic [`MC_BEATS_W-1:0] req_beats,
    input  logic [  `MC_TAG_W-1:0] req_tag,

    output logic                  rsp_valid,
    input  logic                  rsp_ready,
    output logic [`MC_BEAT_W-1:0] rsp_data,
    output logic [ `MC_TAG_W-1:0] rsp_tag,
    output logic                  rsp_last,

    input logic [`MC_CFG_W-1:0] slot_cfg,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    input  logic                     dram_valid,
    input  logic [   `MC_BEAT_W-1:0] dram_data,

    output logic [`MC_EV_N-1:0] cmd_ev,
    output logic                col_first,
    output logic                row_first,
    output logic [  `MC_QA_W:0] occ,
    output logic                lost
);

  logic [`MC_QUEUE_DEPTH-1:0] wait_vec, after;
  logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank;
  logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row;
  logic [`MC_QUEUE_DEPTH-1:0][ `MC_COL_W-1:0] e_col;
  logic [`MC_QUEUE_DEPTH-1:0][  `MC_RA_W-1:0] e_slot;
  logic [`MC_QA_W-1:0] head, tail, c_idx, r_idx;
  logic [`MC_RA_W-1:0] c_slot, rob_tail, done_slot;
  logic [`MC_BANK_W-1:0] alloc_bank;
  logic [ `MC_ROW_W-1:0] alloc_row;
  logic [ `MC_TAG_W-1:0] q_tag;
  logic alloc, q_last, q_reuse, retire, rob_room, done_valid;

  mc_front u_front (
      .clk,
      .rst_n,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .slot_cfg,
      .rob_tail,
      .rob_room,
      .col_fire(cmd_ev[`MC_EV_RD]),
      .col_idx (c_idx),
      .row_fire(cmd_ev[`MC_EV_ROW]),
      .row_idx (r_idx),
      .done_valid,
      .done_slot,
      .wait_vec,
      .e_bank,
      .e_row,
      .e_col,
      .e_slot,
      .head,
      .after,
      .count   (occ),
      .alloc,
      .tail,
      .alloc_bank,
      .alloc_row,
      .q_tag,
      .q_last,
      .q_reuse,
      .retire,
      .col_first,
      .row_first
  );

  mc_core u_core (
      .clk,
      .rst_n,
      .wait_vec,
      .e_bank,
      .e_row,
      .e_col,
      .e_slot,
      .head,
      .after,
      .alloc,
      .tail,
      .alloc_bank,
      .alloc_row,
      .row_valid,
      .row_cmd,
      .row_bank,
      .row_addr,
      .col_valid,
      .col_bank,
      .col_addr,
      .cmd_ev,
      .c_idx,
      .c_slot,
      .r_idx
  );

  mc_back u_back (
      .clk,
      .rst_n,
      .rd_fire    (cmd_ev[`MC_EV_RD]),
      .rd_slot    (c_slot),
      .dram_valid,
      .dram_data,
      .slot_cfg,
      .alloc,
      .alloc_tag  (q_tag),
      .alloc_last (q_last),
      .alloc_reuse(q_reuse),
      .retire,
      .rob_tail,
      .rob_room,
      .done_valid,
      .done_slot,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .lost
  );

endmodule : mc_top
