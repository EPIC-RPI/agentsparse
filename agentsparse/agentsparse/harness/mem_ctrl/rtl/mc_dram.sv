// Module:     mc_dram
// Function:   The DRAM side of the command pipeline: the bank and channel timing state,
//             the refresh manager, and stage I (mc_cmd), which issues the registered
//             picks. Gives the scheduler the state next cycle will have if the pending
//             commands issue.
// Golden:     none (structural)
// Latency:    picks registered in cycle t issue in cycle t (they were picked in t-1)
// Interfaces: c_v/c_bank/c_col, r_v/r_act/r_bank/r_row (picks) -> row_valid/row_cmd/
//             row_bank/row_addr, col_valid/col_bank/col_addr (DRAM buses); cmd_ev;
//             bank_open, bank_row (now); bank_*_n, *_ok_bg_n (next cycle); busy
// Parameters: NB, NBG, BANK_W, BA_W, BG_W, ROW_W, COL_W, ROW_CMD_W, EV_N, EV_ACT, EV_PRE,
//             EV_PREA, EV_REF, EV_RD
`include "mc_params.svh"

module mc_dram (
    input logic clk,
    input logic rst_n,

    input logic                  c_v,
    input logic [`MC_BANK_W-1:0] c_bank,
    input logic [ `MC_COL_W-1:0] c_col,
    input logic                  r_v,
    input logic [`MC_BANK_W-1:0] r_bank,
    input logic [ `MC_ROW_W-1:0] r_row,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    output logic [     `MC_EV_N-1:0] cmd_ev,

    output logic [ `MC_NB-1:0]                bank_open,
    output logic [ `MC_NB-1:0][`MC_ROW_W-1:0] bank_row,
    output logic [ `MC_NB-1:0]                bank_open_n,
    output logic [ `MC_NB-1:0]                bank_act_ok_n,
    output logic [ `MC_NB-1:0]                bank_rd_ok_n,
    output logic [ `MC_NB-1:0]                bank_pre_ok_n,
    output logic [`MC_NBG-1:0]                act_ok_bg_n,
    output logic [`MC_NBG-1:0]                rd_ok_bg_n,
    output logic                              busy
);

  logic [`MC_NB-1:0] bank_act_ok, bank_rd_ok, bank_pre_ok;
  logic [`MC_NBG-1:0] act_ok_bg, rd_ok_bg;
  logic ref_ok, ref_valid, ref_is_ref, row_pend, act_pend, rd_pend;

  mc_banks u_banks (
      .clk,
      .rst_n,
      .act_fire (cmd_ev[`MC_EV_ACT]),
      .pre_fire (cmd_ev[`MC_EV_PRE]),
      .prea_fire(cmd_ev[`MC_EV_PREA]),
      .rd_fire  (cmd_ev[`MC_EV_RD]),
      .row_pend,
      .rd_pend,
      .row_bank (r_bank),
      .act_row  (r_row),
      .rd_bank  (c_bank),
      .bank_open,
      .bank_row,
      .bank_act_ok,
      .bank_rd_ok,
      .bank_pre_ok,
      .bank_open_n,
      .bank_act_ok_n,
      .bank_rd_ok_n,
      .bank_pre_ok_n
  );

  mc_chan u_chan (
      .clk,
      .rst_n,
      .act_fire(cmd_ev[`MC_EV_ACT]),
      .rd_fire (cmd_ev[`MC_EV_RD]),
      .ref_fire(cmd_ev[`MC_EV_REF]),
      .act_pend,
      .rd_pend,
      .act_bg  (r_bank[`MC_BANK_W-1:`MC_BA_W]),
      .rd_bg   (c_bank[`MC_BANK_W-1:`MC_BA_W]),
      .act_ok_bg,
      .rd_ok_bg,
      .ref_ok,
      .act_ok_bg_n,
      .rd_ok_bg_n
  );

  mc_refresh u_refresh (
      .clk,
      .rst_n,
      .bank_open,
      .bank_pre_ok,
      .bank_act_ok,
      .ref_ok,
      .busy,
      .cmd_valid(ref_valid),
      .cmd_ref  (ref_is_ref)
  );

  mc_cmd u_cmd (
      .c_v,
      .c_bank,
      .c_col,
      .r_v,
      .r_bank,
      .r_row,
      .bank_open,
      .bank_act_ok,
      .bank_rd_ok,
      .bank_pre_ok,
      .act_ok_bg,
      .rd_ok_bg,
      .ref_valid,
      .ref_is_ref,
      .busy,
      .row_valid,
      .row_cmd,
      .row_bank,
      .row_addr,
      .col_valid,
      .col_bank,
      .col_addr,
      .cmd_ev,
      .row_pend,
      .act_pend,
      .rd_pend
  );

endmodule : mc_dram
