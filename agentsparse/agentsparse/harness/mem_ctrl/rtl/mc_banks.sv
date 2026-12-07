// Module:     mc_banks
// Function:   One mc_bank per bank of the channel, each picking the commands addressed
//             to it; gathers the banks' state, now and next cycle, into vectors.
// Golden:     none (structural)
// Latency:    1 cycle (as mc_bank)
// Interfaces: issued and pending commands (as mc_bank) -> bank_open, bank_row,
//             bank_act_ok, bank_rd_ok, bank_pre_ok (now) and bank_open_n, bank_act_ok_n,
//             bank_rd_ok_n, bank_pre_ok_n (next cycle), one entry per bank (levels)
// Parameters: NB, BANK_W, ROW_W
`include "mc_params.svh"

module mc_banks (
    input logic clk,
    input logic rst_n,

    input logic                  act_fire,
    input logic                  pre_fire,
    input logic                  prea_fire,
    input logic                  rd_fire,
    input logic                  row_pend,
    input logic                  rd_pend,
    input logic [`MC_BANK_W-1:0] row_bank,
    input logic [ `MC_ROW_W-1:0] act_row,
    input logic [`MC_BANK_W-1:0] rd_bank,

    output logic [`MC_NB-1:0]                bank_open,
    output logic [`MC_NB-1:0][`MC_ROW_W-1:0] bank_row,
    output logic [`MC_NB-1:0]                bank_act_ok,
    output logic [`MC_NB-1:0]                bank_rd_ok,
    output logic [`MC_NB-1:0]                bank_pre_ok,
    output logic [`MC_NB-1:0]                bank_open_n,
    output logic [`MC_NB-1:0]                bank_act_ok_n,
    output logic [`MC_NB-1:0]                bank_rd_ok_n,
    output logic [`MC_NB-1:0]                bank_pre_ok_n
);

  for (genvar b = 0; b < `MC_NB; b++) begin : gen_bank
    mc_bank #(
        .B(b)
    ) u_bank (
        .clk,
        .rst_n,
        .act_fire,
        .pre_fire,
        .prea_fire,
        .rd_fire,
        .row_pend,
        .rd_pend,
        .row_bank,
        .act_row,
        .rd_bank,
        .open    (bank_open[b]),
        .row     (bank_row[b]),
        .act_ok  (bank_act_ok[b]),
        .rd_ok   (bank_rd_ok[b]),
        .pre_ok  (bank_pre_ok[b]),
        .open_n  (bank_open_n[b]),
        .act_ok_n(bank_act_ok_n[b]),
        .rd_ok_n (bank_rd_ok_n[b]),
        .pre_ok_n(bank_pre_ok_n[b])
    );
  end

endmodule : mc_banks
