// Module:     mc_scheduler
// Function:   The deciding side of the command pipeline: the per-entry hit bits, the
//             registered guard facts, and stage P (mc_sched), which picks next cycle's
//             RD and row command from the queue.
// Golden:     none (structural)
// Latency:    1 cycle (queue and bank state in cycle t -> picks registered for t+1)
// Interfaces: queue state and the new entry (wait_vec, e_*, head, after, alloc, tail,
//             alloc_bank, alloc_row); bank_open, bank_row, next-cycle legality, busy,
//             act_fire, pre_fire, prea_fire (from mc_dram) -> picks c_v/c_idx/c_bank/c_col/c_slot,
//             r_v/r_idx/r_bank/r_row
// Parameters: QUEUE_DEPTH, QA_W, RA_W, NB, NBG, BANK_W, ROW_W, COL_W
`include "mc_params.svh"

module mc_scheduler (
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

    input logic [ `MC_NB-1:0]                bank_open,
    input logic [ `MC_NB-1:0][`MC_ROW_W-1:0] bank_row,
    input logic [ `MC_NB-1:0]                bank_open_n,
    input logic [ `MC_NB-1:0]                bank_act_ok_n,
    input logic [ `MC_NB-1:0]                bank_rd_ok_n,
    input logic [ `MC_NB-1:0]                bank_pre_ok_n,
    input logic [`MC_NBG-1:0]                act_ok_bg_n,
    input logic [`MC_NBG-1:0]                rd_ok_bg_n,
    input logic                              busy,
    input logic                              act_fire,
    input logic                              pre_fire,
    input logic                              prea_fire,

    output logic                  c_v,
    output logic [  `MC_QA_W-1:0] c_idx,
    output logic [`MC_BANK_W-1:0] c_bank,
    output logic [ `MC_COL_W-1:0] c_col,
    output logic [  `MC_RA_W-1:0] c_slot,
    output logic                  r_v,
    output logic [  `MC_QA_W-1:0] r_idx,
    output logic [`MC_BANK_W-1:0] r_bank,
    output logic [ `MC_ROW_W-1:0] r_row
);

  logic [`MC_QUEUE_DEPTH-1:0] hit_vec;
  logic [`MC_NB-1:0] hit_waiting;
  logic old_valid, old_conflict;
  logic [  `MC_QA_W-1:0] old_idx;
  logic [`MC_BANK_W-1:0] old_bank;

  mc_hits u_hits (
      .clk,
      .rst_n,
      .alloc,
      .alloc_idx(tail),
      .alloc_bank,
      .alloc_row,
      .bank_open,
      .bank_row,
      .act_fire,
      .pre_fire,
      .prea_fire,
      .cmd_bank (r_bank),
      .cmd_row  (r_row),
      .e_bank,
      .e_row,
      .hit_vec
  );

  mc_policy u_policy (
      .clk,
      .rst_n,
      .wait_vec,
      .hit_vec,
      .e_bank,
      .head,
      .after,
      .bank_open,
      .hit_waiting,
      .old_valid,
      .old_idx,
      .old_bank,
      .old_conflict
  );

  mc_sched u_sched (
      .clk,
      .rst_n,
      .wait_vec,
      .hit_vec,
      .e_bank,
      .e_row,
      .e_col,
      .e_slot,
      .head,
      .after,
      .bank_open_n,
      .bank_act_ok_n,
      .bank_rd_ok_n,
      .bank_pre_ok_n,
      .act_ok_bg_n,
      .rd_ok_bg_n,
      .hit_waiting,
      .old_valid,
      .old_idx,
      .old_bank,
      .old_conflict,
      .block   (busy),
      .col_v   (c_v),
      .col_idx (c_idx),
      .col_bank(c_bank),
      .col_col (c_col),
      .col_slot(c_slot),
      .row_v   (r_v),
      .row_idx (r_idx),
      .row_bank(r_bank),
      .row_row (r_row)
  );

endmodule : mc_scheduler
