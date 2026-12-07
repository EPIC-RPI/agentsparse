// Module:     mc_sched
// Function:   Stage P of the pipelined scheduler: picks next cycle's commands. Of the
//             waiting entries whose command will be legal next cycle (the timers'
//             predictions), the oldest with a RD (its row open) and the oldest with a row
//             command (ACT on a closed bank, PRE on a bank open on another row).
//             FR-FCFS: every waiting entry competes; FCFS: only the oldest.
// Golden:     model/sched.py::schedule
// Latency:    1 cycle (state in cycle t -> picks registered, issued by mc_cmd in t+1)
// Interfaces: wait_vec, hit_vec, e_bank, e_row, e_col, e_slot, head (queue);
//             bank_open_n, bank_act_ok_n, bank_rd_ok_n, bank_pre_ok_n, act_ok_bg_n,
//             rd_ok_bg_n (next-cycle legality); hit_waiting, old_* (guards); after (age
//             order); block ->
//             col_v/col_idx/col_bank/col_col/col_slot, row_v/row_idx/row_bank/row_row
//             (registered picks; a row pick is an ACT exactly when its bank is closed)
// Parameters: QUEUE_DEPTH, QA_W, RA_W, NB, NBG, BANK_W, BA_W, BG_W, ROW_W, COL_W, FRFCFS
//
// Design follows FR-FCFS (Rixner et al., ISCA 2000; Ramulator 2.1 frfcfs.cpp) with two
// starvation guards: no PRE to a bank some waiting entry hits, unless the oldest entry
// asks; no RD to the bank the oldest entry waits to precharge. The entry whose RD issues
// this cycle is not picked again.
`include "mc_params.svh"

module mc_sched (
    input logic clk,
    input logic rst_n,

    input logic [`MC_QUEUE_DEPTH-1:0]                 wait_vec,
    input logic [`MC_QUEUE_DEPTH-1:0]                 hit_vec,
    input logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    input logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row,
    input logic [`MC_QUEUE_DEPTH-1:0][ `MC_COL_W-1:0] e_col,
    input logic [`MC_QUEUE_DEPTH-1:0][  `MC_RA_W-1:0] e_slot,
    input logic [       `MC_QA_W-1:0]                 head,
    input logic [`MC_QUEUE_DEPTH-1:0]                 after,

    input logic [ `MC_NB-1:0] bank_open_n,
    input logic [ `MC_NB-1:0] bank_act_ok_n,
    input logic [ `MC_NB-1:0] bank_rd_ok_n,
    input logic [ `MC_NB-1:0] bank_pre_ok_n,
    input logic [`MC_NBG-1:0] act_ok_bg_n,
    input logic [`MC_NBG-1:0] rd_ok_bg_n,

    input logic [    `MC_NB-1:0] hit_waiting,
    input logic                  old_valid,
    input logic [  `MC_QA_W-1:0] old_idx,
    input logic [`MC_BANK_W-1:0] old_bank,
    input logic                  old_conflict,
    input logic                  block,

    output logic                  col_v,
    output logic [  `MC_QA_W-1:0] col_idx,
    output logic [`MC_BANK_W-1:0] col_bank,
    output logic [ `MC_COL_W-1:0] col_col,
    output logic [  `MC_RA_W-1:0] col_slot,
    output logic                  row_v,
    output logic [  `MC_QA_W-1:0] row_idx,
    output logic [`MC_BANK_W-1:0] row_bank,
    output logic [ `MC_ROW_W-1:0] row_row
);

  localparam int unsigned D = `MC_QUEUE_DEPTH;  // entries

  logic [D-1:0] col_c, act_c, pre_c, col_req, row_req, waiting, is_old;
  logic [D-1:0][`MC_BG_W-1:0] e_bg;
  logic col_found, row_found, col_v_q, row_v_q;
  logic [`MC_QA_W-1:0] col_pick, row_pick, col_idx_q, row_idx_q;
  logic [`MC_BANK_W-1:0] col_bank_q, col_bank_d, row_bank_q, row_bank_d;
  logic [`MC_COL_W-1:0] col_col_q, col_col_d;
  logic [`MC_RA_W-1:0] col_slot_q, col_slot_d;
  logic [`MC_ROW_W-1:0] row_row_q, row_row_d;

  always_comb begin
    for (int e = 0; e < D; e++) begin
      e_bg[e] = e_bank[e][`MC_BANK_W-1:`MC_BA_W];  // the entry's bank group
      waiting[e] = wait_vec[e] && !(col_v_q && col_idx_q == `MC_QA_W'(e));
      is_old[e] = old_valid && (old_idx == `MC_QA_W'(e));
      col_c[e] = waiting[e] && hit_vec[e] && bank_rd_ok_n[e_bank[e]] && rd_ok_bg_n[e_bg[e]]
                 && !(old_conflict && e_bank[e] == old_bank);
      act_c[e] = waiting[e] && !bank_open_n[e_bank[e]] && bank_act_ok_n[e_bank[e]]
                 && act_ok_bg_n[e_bg[e]];
      pre_c[e] = waiting[e] && bank_open_n[e_bank[e]] && !hit_vec[e]
                 && bank_pre_ok_n[e_bank[e]] && (!hit_waiting[e_bank[e]] || is_old[e]);
      // FR-FCFS: every waiting entry competes; FCFS: only the oldest.
      col_req[e] = !block && (`MC_FRFCFS || is_old[e]) && col_c[e];
      row_req[e] = !block && (`MC_FRFCFS || is_old[e]) && (act_c[e] || pre_c[e]);
    end
  end

  mc_pick_oldest u_col (
      .req  (col_req),
      .head,
      .after,
      .found(col_found),
      .idx  (col_pick)
  );
  mc_pick_oldest u_row (
      .req  (row_req),
      .head,
      .after,
      .found(row_found),
      .idx  (row_pick)
  );

  assign col_v    = col_v_q;
  assign col_idx  = col_idx_q;
  assign col_bank = col_bank_q;
  assign col_col  = col_col_q;
  assign col_slot = col_slot_q;
  assign row_v    = row_v_q;
  assign row_idx  = row_idx_q;
  assign row_bank = row_bank_q;
  assign row_row  = row_row_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      col_v_q <= 1'b0;
      row_v_q <= 1'b0;
    end else begin
      col_v_q <= col_found;
      row_v_q <= row_found;
    end
  end

  // The picks' fields: read only while their valid is high, so they need no reset.
  always_comb begin
    col_bank_d = e_bank[col_pick];
    col_col_d  = e_col[col_pick];
    col_slot_d = e_slot[col_pick];
    row_bank_d = e_bank[row_pick];
    row_row_d  = e_row[row_pick];
  end

  always_ff @(posedge clk) begin
    col_idx_q  <= col_pick;
    col_bank_q <= col_bank_d;
    col_col_q  <= col_col_d;
    col_slot_q <= col_slot_d;
    row_idx_q  <= row_pick;
    row_bank_q <= row_bank_d;
    row_row_q  <= row_row_d;
  end

endmodule : mc_sched
