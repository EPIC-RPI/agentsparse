// Module:     mc_cmd
// Function:   Stage I, the command generator: checks the registered picks against the
//             DRAM state now, puts them on the row and column buses (refresh first; a row
//             command never on the RD's bank; with one bus the RD wins), and reports what
//             issued and what may have issued (the pending commands the timers predict
//             with).
// Golden:     model/cmd.py::arbitrate
// Latency:    combinational
// Interfaces: c_v/c_bank/c_col, r_v/r_bank/r_row (picks); bank_open, bank_act_ok,
//             bank_rd_ok, bank_pre_ok, act_ok_bg, rd_ok_bg (state now); ref_valid,
//             ref_is_ref, busy (refresh) -> row_valid/row_cmd/row_bank/row_addr,
//             col_valid/col_bank/col_addr (DRAM buses); cmd_ev (issued commands and
//             events, bits EV_*); row_pend, act_pend, rd_pend (may issue now)
// Parameters: NB, NBG, BANK_W, BA_W, BG_W, ROW_W, COL_W, ROW_CMD_W, ROW_ACT, ROW_PRE,
//             ROW_PREA, ROW_REF, DUAL_CMD, EV_N, EV_ACT, EV_PRE, EV_PREA, EV_REF, EV_RD,
//             EV_ROW, EV_BUSY, EV_DROP, EV_YIELD
//
// Design follows Ramulator 2.1's HBM controller (a row and a column command slot per
// cycle, hbm_controller_base.cpp) and its generic controller (one command per cycle).
// A row pick is an ACT exactly when its bank is closed now: the predictions it was made on
// are pessimistic only, so a bank predicted closed is closed. The check here never fails when the picks were made on exact predictions (EV_DROP
// counts the cycles it would have, and the testbenches require zero). Refresh commands
// are not pending commands: they issue only while busy, and busy stops the picks.
`include "mc_params.svh"

module mc_cmd (
    input logic                  c_v,
    input logic [`MC_BANK_W-1:0] c_bank,
    input logic [ `MC_COL_W-1:0] c_col,
    input logic                  r_v,
    input logic [`MC_BANK_W-1:0] r_bank,
    input logic [ `MC_ROW_W-1:0] r_row,

    input logic [ `MC_NB-1:0] bank_open,
    input logic [ `MC_NB-1:0] bank_act_ok,
    input logic [ `MC_NB-1:0] bank_rd_ok,
    input logic [ `MC_NB-1:0] bank_pre_ok,
    input logic [`MC_NBG-1:0] act_ok_bg,
    input logic [`MC_NBG-1:0] rd_ok_bg,
    input logic               ref_valid,
    input logic               ref_is_ref,
    input logic               busy,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    output logic [     `MC_EV_N-1:0] cmd_ev,
    output logic                     row_pend,
    output logic                     act_pend,
    output logic                     rd_pend
);

  logic r_act, col_legal, row_legal, col_go, row_go;

  always_comb begin
    r_act = !bank_open[r_bank];  // the row pick opens a closed bank, or closes an open one
    col_legal = bank_rd_ok[c_bank] && rd_ok_bg[c_bank[`MC_BANK_W-1:`MC_BA_W]];
    row_legal = r_act ? (bank_act_ok[r_bank] && act_ok_bg[r_bank[`MC_BANK_W-1:`MC_BA_W]])
                      : bank_pre_ok[r_bank];
    col_go = c_v && !busy && col_legal;
    row_go = r_v && !busy && row_legal && !(col_go && c_bank == r_bank)
             && (`MC_DUAL_CMD || !col_go);
    row_valid = ref_valid || row_go;
    row_bank = r_bank;
    row_addr = r_row;
    if (ref_valid) begin
      row_cmd  = ref_is_ref ? `MC_ROW_CMD_W'(`MC_ROW_REF) : `MC_ROW_CMD_W'(`MC_ROW_PREA);
      row_bank = '0;
      row_addr = '0;
    end else begin
      row_cmd = r_act ? `MC_ROW_CMD_W'(`MC_ROW_ACT) : `MC_ROW_CMD_W'(`MC_ROW_PRE);
    end
    cmd_ev = '0;
    cmd_ev[`MC_EV_ACT] = row_go && r_act;
    cmd_ev[`MC_EV_PRE] = row_go && !r_act;
    cmd_ev[`MC_EV_PREA] = ref_valid && !ref_is_ref;
    cmd_ev[`MC_EV_REF] = ref_valid && ref_is_ref;
    cmd_ev[`MC_EV_RD] = col_go;
    cmd_ev[`MC_EV_ROW] = row_go;
    cmd_ev[`MC_EV_BUSY] = busy;
    cmd_ev[`MC_EV_DROP] = !busy && ((c_v && !col_legal) || (r_v && !row_legal));
    cmd_ev[`MC_EV_YIELD] = r_v && !busy && row_legal && !row_go;
  end

  assign col_valid = col_go;
  assign col_bank  = c_bank;
  assign col_addr  = c_col;
  assign row_pend  = r_v;  // may issue now: what the predictions assume
  assign act_pend  = r_v;  // the row pick may be an ACT (pessimistic for a PRE)
  assign rd_pend   = c_v;

endmodule : mc_cmd
