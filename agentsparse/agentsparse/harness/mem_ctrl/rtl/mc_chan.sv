// Module:     mc_chan
// Function:   The timings above one bank: RD to RD (CCD_S any bank, CCD_L same bank
//             group), ACT to ACT (RRD_S, RRD_L), at most four ACTs per FAW window, REF to
//             anything (RFC). Says, per bank group, whether a RD or an ACT may issue now
//             and, given the commands pending now, next cycle.
// Golden:     model/chan.py::chan_trace
// Latency:    1 cycle (a command in cycle t changes the outputs from cycle t+1)
// Interfaces: act_fire/act_bg, rd_fire/rd_bg, ref_fire (issued); act_pend, rd_pend,
//             (no ref_pend: a REF only issues while the scheduler is stopped); no handshake -> act_ok_bg, rd_ok_bg,
//             ref_ok (now) and act_ok_bg_n, rd_ok_bg_n (next cycle) (levels)
// Parameters: NBG, BG_W, FAW_ACTS, T_CCD_S, T_CCD_L, T_RRD_S, T_RRD_L, T_FAW, T_RFC
//
// Design follows Ramulator 2.1's channel and bank-group constraints (hbm2.py
// "PseudoChannel" and "BankGroup" rows, including the windowed nFAW); the FAW window is
// a ring of four timers, one per remembered ACT.
`include "mc_params.svh"

module mc_chan (
    input logic clk,
    input logic rst_n,

    input logic                act_fire,
    input logic                rd_fire,
    input logic                ref_fire,
    input logic                act_pend,
    input logic                rd_pend,
    input logic [`MC_BG_W-1:0] act_bg,
    input logic [`MC_BG_W-1:0] rd_bg,

    output logic [`MC_NBG-1:0] act_ok_bg,
    output logic [`MC_NBG-1:0] rd_ok_bg,
    output logic               ref_ok,
    output logic [`MC_NBG-1:0] act_ok_bg_n,
    output logic [`MC_NBG-1:0] rd_ok_bg_n
);

  localparam int unsigned FW = $clog2(`MC_FAW_ACTS);  // FAW ring pointer bits

  logic ccd_s_ok, rrd_s_ok, rfc_ok, ccd_s_n, rrd_s_n, rfc_n;
  logic [`MC_NBG-1:0] ccd_l_ok, rrd_l_ok, ccd_l_n, rrd_l_n;
  logic [`MC_FAW_ACTS-1:0] faw_ok, faw_n;  // one timer per remembered ACT
  logic [FW-1:0] faw_ptr_q, faw_ptr_d;  // slot of the oldest remembered ACT

  mc_timer #(
      .N(`MC_T_CCD_S)
  ) u_ccd_s (
      .clk,
      .rst_n,
      .start(rd_fire),
      .pend(rd_pend),
      .ok(ccd_s_ok),
      .ok_next(ccd_s_n)
  );
  mc_timer #(
      .N(`MC_T_RRD_S)
  ) u_rrd_s (
      .clk,
      .rst_n,
      .start(act_fire),
      .pend(act_pend),
      .ok(rrd_s_ok),
      .ok_next(rrd_s_n)
  );
  mc_timer #(
      .N(`MC_T_RFC)
  ) u_rfc (
      .clk,
      .rst_n,
      .start(ref_fire),
      .pend(1'b0),
      .ok(rfc_ok),
      .ok_next(rfc_n)
  );

  for (genvar g = 0; g < `MC_NBG; g++) begin : gen_group
    mc_timer #(
        .N(`MC_T_CCD_L)
    ) u_ccd_l (
        .clk,
        .rst_n,
        .start  (rd_fire && rd_bg == `MC_BG_W'(g)),
        .pend   (rd_pend && rd_bg == `MC_BG_W'(g)),
        .ok     (ccd_l_ok[g]),
        .ok_next(ccd_l_n[g])
    );
    mc_timer #(
        .N(`MC_T_RRD_L)
    ) u_rrd_l (
        .clk,
        .rst_n,
        .start  (act_fire && act_bg == `MC_BG_W'(g)),
        .pend   (act_pend && act_bg == `MC_BG_W'(g)),
        .ok     (rrd_l_ok[g]),
        .ok_next(rrd_l_n[g])
    );
  end

  for (genvar k = 0; k < `MC_FAW_ACTS; k++) begin : gen_faw
    mc_timer #(
        .N(`MC_T_FAW)
    ) u_faw (
        .clk,
        .rst_n,
        .start  (act_fire && faw_ptr_q == FW'(k)),
        .pend   (act_pend && faw_ptr_q == FW'(k)),
        .ok     (faw_ok[k]),
        .ok_next(faw_n[k])
    );
  end

  assign faw_ptr_d   = act_fire ? faw_ptr_q + FW'(1) : faw_ptr_q;
  assign act_ok_bg   = {`MC_NBG{rrd_s_ok && faw_ok[faw_ptr_q] && rfc_ok}} & rrd_l_ok;
  assign rd_ok_bg    = {`MC_NBG{ccd_s_ok}} & ccd_l_ok;
  assign ref_ok      = rfc_ok;
  // A pending ACT makes the oldest slot's timer predict "not ok": conservative whether or
  // not that ACT issues (and RRD_S > 1 forbids an ACT next cycle anyway).
  assign act_ok_bg_n = {`MC_NBG{rrd_s_n && faw_n[faw_ptr_q] && rfc_n}} & rrd_l_n;
  assign rd_ok_bg_n  = {`MC_NBG{ccd_s_n}} & ccd_l_n;

  always_ff @(posedge clk) begin
    if (!rst_n) faw_ptr_q <= '0;
    else faw_ptr_q <= faw_ptr_d;
  end

endmodule : mc_chan
