// Module:     mc_core
// Function:   The command pipeline: mc_scheduler picks next cycle's commands from the
//             queue (stage P), mc_dram issues them against the DRAM's timing state
//             (stage I) and keeps that state.
// Golden:     none (structural)
// Latency:    a waiting entry's command issues 1 cycle after the cycle it becomes the
//             pick (decision latency 1 cycle)
// Interfaces: queue state and the new entry (wait_vec, e_bank, e_row, e_col, e_slot,
//             head, after, alloc, tail, alloc_bank, alloc_row) -> row_valid/row_cmd/row_bank/
//             row_addr, col_valid/col_bank/col_addr (DRAM buses); cmd_ev; c_idx, c_slot,
//             r_idx (the entries the issued commands belong to)
// Parameters: QUEUE_DEPTH, QA_W, RA_W, NB, NBG, BANK_W, ROW_W, COL_W, ROW_CMD_W, EV_N,
//             EV_ACT, EV_PRE, EV_PREA
`include "mc_params.svh"

module mc_core (
    input logic clk,
    input logic rst_n,

    input logic [`MC_QUEUE_DEPTH-1:0]                 wait_vec,
    input logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    input logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row,
    input logic [`MC_QUEUE_DEPTH-1:0][ `MC_COL_W-1:0] e_col,
    input logic [`MC_QUEUE_DEPTH-1:0][  `MC_RA_W-1:0] e_slot,
    input logic [       `MC_QA_W-1:0]                 head,
    input logic [`MC_QUEUE_DEPTH-1:0]                 after,
    input logic                                       alloc,
    input logic [       `MC_QA_W-1:0]                 tail,
    input logic [     `MC_BANK_W-1:0]                 alloc_bank,
    input logic [      `MC_ROW_W-1:0]                 alloc_row,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    output logic [     `MC_EV_N-1:0] cmd_ev,
    output logic [     `MC_QA_W-1:0] c_idx,
    output logic [     `MC_RA_W-1:0] c_slot,
    output logic [     `MC_QA_W-1:0] r_idx
);

  logic c_v, r_v, busy;
  logic [`MC_BANK_W-1:0] c_bank, r_bank;
  logic [`MC_COL_W-1:0] c_col;
  logic [`MC_ROW_W-1:0] r_row;
  logic [`MC_NB-1:0] bank_open, bank_open_n, bank_act_ok_n, bank_rd_ok_n, bank_pre_ok_n;
  logic [`MC_NB-1:0][`MC_ROW_W-1:0] bank_row;
  logic [`MC_NBG-1:0] act_ok_bg_n, rd_ok_bg_n;

  mc_scheduler u_scheduler (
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
      .bank_open,
      .bank_row,
      .bank_open_n,
      .bank_act_ok_n,
      .bank_rd_ok_n,
      .bank_pre_ok_n,
      .act_ok_bg_n,
      .rd_ok_bg_n,
      .busy,
      .act_fire (cmd_ev[`MC_EV_ACT]),
      .pre_fire (cmd_ev[`MC_EV_PRE]),
      .prea_fire(cmd_ev[`MC_EV_PREA]),
      .c_v,
      .c_idx,
      .c_bank,
      .c_col,
      .c_slot,
      .r_v,
      .r_idx,
      .r_bank,
      .r_row
  );

  mc_dram u_dram (
      .clk,
      .rst_n,
      .c_v,
      .c_bank,
      .c_col,
      .r_v,
      .r_bank,
      .r_row,
      .row_valid,
      .row_cmd,
      .row_bank,
      .row_addr,
      .col_valid,
      .col_bank,
      .col_addr,
      .cmd_ev,
      .bank_open,
      .bank_row,
      .bank_open_n,
      .bank_act_ok_n,
      .bank_rd_ok_n,
      .bank_pre_ok_n,
      .act_ok_bg_n,
      .rd_ok_bg_n,
      .busy
  );

endmodule : mc_core
