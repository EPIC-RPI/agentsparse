// Module:     mc_bank
// Function:   The state of DRAM bank B as the controller tracks it: closed, or open with
//             a row, and the five bank-scope timings (RCD, RAS, RC, RP, RTP) that say
//             which command may issue now and, given the commands pending now, next cycle.
// Golden:     model/bank.py::bank_trace
// Latency:    1 cycle (a command in cycle t changes the outputs from cycle t+1)
// Interfaces: act_fire/pre_fire/rd_fire with row_bank, act_row and rd_bank, prea_fire
//             (issued commands); row_pend with row_bank, rd_pend with rd_bank (scheduler
//             commands that may issue now; PREA only issues while the scheduler is
//             stopped); no handshake -> open, row, act_ok, rd_ok, pre_ok
//             (now) and open_n, act_ok_n, rd_ok_n, pre_ok_n (next cycle) (levels)
// Parameters: BANK_W, ROW_W, T_RCD, T_RAS, T_RC, T_RP, T_RTP (and module parameter B,
//             the bank's index, set by each instance)
//
// Design follows Ramulator 2.1's bank state (Opened / Closed) and bank-level rules
// (hbm2.py, "Bank" rows); "activating" is open while RCD runs, "precharging" is closed
// while RP runs.
`include "mc_params.svh"

module mc_bank #(
    parameter int unsigned B = 0  // this bank's index (bank group * NBA + bank)
) (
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

    output logic                 open,
    output logic [`MC_ROW_W-1:0] row,
    output logic                 act_ok,
    output logic                 rd_ok,
    output logic                 pre_ok,
    output logic                 open_n,
    output logic                 act_ok_n,
    output logic                 rd_ok_n,
    output logic                 pre_ok_n
);

  logic open_q, open_d;
  logic [`MC_ROW_W-1:0] row_q, row_d;
  logic row_hit, rd_hit;  // a row or column command is for this bank
  logic act, pre, rd, act_p, pre_p, rd_p;  // issued / pending commands to this bank
  logic rcd_ok, ras_ok, rc_ok, rp_ok, rtp_ok, rcd_n, ras_n, rc_n, rp_n, rtp_n;

  assign row_hit = (row_bank == `MC_BANK_W'(B));
  assign rd_hit  = (rd_bank == `MC_BANK_W'(B));
  assign act     = act_fire && row_hit;
  assign pre     = prea_fire || (pre_fire && row_hit);
  assign rd      = rd_fire && rd_hit;
  assign act_p   = row_pend && row_hit;  // a pending row pick may be an ACT or a PRE:
  assign pre_p   = row_pend && row_hit;  // predict both (no command can follow next cycle)
  assign rd_p    = rd_pend && rd_hit;

  // ACT -> RD, ACT -> PRE, ACT -> ACT, PRE -> ACT, RD -> PRE
  mc_timer #(
      .N(`MC_T_RCD)
  ) u_rcd (
      .clk,
      .rst_n,
      .start(act),
      .pend(act_p),
      .ok(rcd_ok),
      .ok_next(rcd_n)
  );
  mc_timer #(
      .N(`MC_T_RAS)
  ) u_ras (
      .clk,
      .rst_n,
      .start(act),
      .pend(act_p),
      .ok(ras_ok),
      .ok_next(ras_n)
  );
  mc_timer #(
      .N(`MC_T_RC)
  ) u_rc (
      .clk,
      .rst_n,
      .start(act),
      .pend(act_p),
      .ok(rc_ok),
      .ok_next(rc_n)
  );
  mc_timer #(
      .N(`MC_T_RP)
  ) u_rp (
      .clk,
      .rst_n,
      .start(pre),
      .pend(pre_p),
      .ok(rp_ok),
      .ok_next(rp_n)
  );
  mc_timer #(
      .N(`MC_T_RTP)
  ) u_rtp (
      .clk,
      .rst_n,
      .start(rd),
      .pend(rd_p),
      .ok(rtp_ok),
      .ok_next(rtp_n)
  );

  always_comb begin
    open_d = open_q;
    row_d  = row_q;
    if (act) begin
      open_d = 1'b1;
      row_d  = act_row;
    end else if (pre) begin
      open_d = 1'b0;
    end
  end

  assign open     = open_q;
  assign row      = row_q;
  assign act_ok   = !open_q && rp_ok && rc_ok;
  assign rd_ok    = open_q && rcd_ok;
  assign pre_ok   = open_q && ras_ok && rtp_ok;
  assign open_n   = act_p || (open_q && !pre_p);
  assign act_ok_n = !open_n && rp_n && rc_n;
  assign rd_ok_n  = open_n && rcd_n;
  assign pre_ok_n = open_n && ras_n && rtp_n;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      open_q <= 1'b0;
      row_q  <= '0;
    end else begin
      open_q <= open_d;
      row_q  <= row_d;
    end
  end

endmodule : mc_bank
