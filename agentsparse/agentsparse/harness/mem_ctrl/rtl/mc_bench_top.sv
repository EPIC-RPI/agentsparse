// Module:     mc_bench_top
// Function:   The controller alone with the harness's counters, for testbenches that
//             drive the user port directly (sim/test_mc_top.py).
// Golden:     none (structural)
// Latency:    as mc_top
// Interfaces: as mc_top, with cnt_clear -> cnt (the counters) in place of the event port
// Parameters: ADDR_W, BEATS_W, TAG_W, BEAT_W, CFG_W, QA_W, BANK_W, ROW_W, COL_W, ROW_CMD_W,
//             N_CNT, CNT_W, EV_N
`include "mc_params.svh"

module mc_bench_top (
    input logic clk,
    input logic rst_n,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MC_ADDR_W-1:0] req_addr,
    input  logic [`MC_BEATS_W-1:0] req_beats,
    input  logic [  `MC_TAG_W-1:0] req_tag,
    output logic                   rsp_valid,
    input  logic                   rsp_ready,
    output logic [ `MC_BEAT_W-1:0] rsp_data,
    output logic [  `MC_TAG_W-1:0] rsp_tag,
    output logic                   rsp_last,
    input  logic [  `MC_CFG_W-1:0] slot_cfg,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    input  logic                     dram_valid,
    input  logic [   `MC_BEAT_W-1:0] dram_data,

    input  logic                                cnt_clear,
    output logic [`MC_N_CNT-1:0][`MC_CNT_W-1:0] cnt,
    output logic                                lost
);

  logic [`MC_EV_N-1:0] cmd_ev;
  logic col_first, row_first;
  logic [`MC_QA_W:0] occ;

  mc_top u_ctrl (
      .clk,
      .rst_n,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .slot_cfg,
      .row_valid,
      .row_cmd,
      .row_bank,
      .row_addr,
      .col_valid,
      .col_bank,
      .col_addr,
      .dram_valid,
      .dram_data,
      .cmd_ev,
      .col_first,
      .row_first,
      .occ,
      .lost
  );

  mc_counters u_counters (
      .clk,
      .rst_n,
      .clear(cnt_clear),
      .cmd_ev,
      .col_first,
      .row_first,
      .occ,
      .req_valid,
      .req_ready,
      .rsp_valid,
      .rsp_ready,
      .cnt
  );

endmodule : mc_bench_top
