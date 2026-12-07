// Module:     mc_sim_top
// Function:   The simulation top: a memory-path unit (`MC_UNIT, by default the
//             pass-through) in front of the port model (mc_port: the card's request limit
//             and platform delay, off by default) and the model controller, whose DRAM
//             buses go to the Python device model in the testbench.
// Golden:     none (structural)
// Latency:    as the unit plus mc_port plus mc_top
// Interfaces: start/done, cfg_base/cfg_len/cfg_user, tbl_addr/tbl_data, out_valid/
//             out_ready/out_data/out_last (the memory-path unit's own); slot_cfg,
//             cnt_clear, cnt, lost (controller); row_* / col_* / dram_* (DRAM buses)
// Parameters: UNIT, ADDR_W, CFG_W, ROW_CMD_W, BANK_W, ROW_W, COL_W, BEAT_W, N_CNT, CNT_W,
//             EV_N, QA_W
//
// The unit sees exactly the memory-path request/response interface (harness.md), so a
// unit written for memory-path runs here unchanged.
`include "mp_params.svh"
`include "mc_params.svh"

module mc_sim_top (
    input logic clk,
    input logic rst_n,

    input  logic                  start,
    output logic                  done,
    input  logic [`MP_ADDR_W-1:0] cfg_base,
    input  logic [ `MP_LEN_W-1:0] cfg_len,
    input  logic [ `MP_CFG_W-1:0] cfg_user,
    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,
    output logic                  out_valid,
    input  logic                  out_ready,
    output logic [ `MP_OUT_W-1:0] out_data,
    output logic                  out_last,

    input  logic [`MC_CFG_W-1:0]                slot_cfg,
    input  logic                                cnt_clear,
    output logic [`MC_N_CNT-1:0][`MC_CNT_W-1:0] cnt,
    output logic                                lost,

    output logic                     row_valid,
    output logic [`MC_ROW_CMD_W-1:0] row_cmd,
    output logic [   `MC_BANK_W-1:0] row_bank,
    output logic [    `MC_ROW_W-1:0] row_addr,
    output logic                     col_valid,
    output logic [   `MC_BANK_W-1:0] col_bank,
    output logic [    `MC_COL_W-1:0] col_addr,
    input  logic                     dram_valid,
    input  logic [   `MC_BEAT_W-1:0] dram_data
);

  logic req_valid, req_ready, rsp_valid, rsp_ready, rsp_last;  // unit <-> port
  logic [ `MP_ADDR_W-1:0] req_addr;
  logic [`MP_BEATS_W-1:0] req_beats;
  logic [`MP_TAG_W-1:0] req_tag, rsp_tag;
  logic [`MP_BEAT_W-1:0] rsp_data;
  logic c_req_valid, c_req_ready, c_rsp_valid, c_rsp_ready, c_rsp_last;  // port <-> ctrl
  logic [ `MP_ADDR_W-1:0] c_req_addr;
  logic [`MP_BEATS_W-1:0] c_req_beats;
  logic [`MP_TAG_W-1:0] c_req_tag, c_rsp_tag;
  logic [`MP_BEAT_W-1:0] c_rsp_data;
  logic [  `MC_EV_N-1:0] cmd_ev;  // controller events -> the harness's counters
  logic col_first, row_first;
  logic [`MC_QA_W:0] occ;

  `MC_UNIT u_unit (
      .clk,
      .rst_n,
      .start,
      .done,
      .cfg_base,
      .cfg_len,
      .cfg_user,
      .tbl_addr,
      .tbl_data,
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
      .out_valid,
      .out_ready,
      .out_data,
      .out_last
  );

  mc_port u_port (
      .clk,
      .rst_n,
      .up_req_valid(req_valid),
      .up_req_ready(req_ready),
      .up_req_addr (req_addr),
      .up_req_beats(req_beats),
      .up_req_tag  (req_tag),
      .up_rsp_valid(rsp_valid),
      .up_rsp_ready(rsp_ready),
      .up_rsp_data (rsp_data),
      .up_rsp_tag  (rsp_tag),
      .up_rsp_last (rsp_last),
      .dn_req_valid(c_req_valid),
      .dn_req_ready(c_req_ready),
      .dn_req_addr (c_req_addr),
      .dn_req_beats(c_req_beats),
      .dn_req_tag  (c_req_tag),
      .dn_rsp_valid(c_rsp_valid),
      .dn_rsp_ready(c_rsp_ready),
      .dn_rsp_data (c_rsp_data),
      .dn_rsp_tag  (c_rsp_tag),
      .dn_rsp_last (c_rsp_last)
  );

  mc_top u_ctrl (
      .clk,
      .rst_n,
      .req_valid(c_req_valid),
      .req_ready(c_req_ready),
      .req_addr (c_req_addr),
      .req_beats(c_req_beats),
      .req_tag  (c_req_tag),
      .rsp_valid(c_rsp_valid),
      .rsp_ready(c_rsp_ready),
      .rsp_data (c_rsp_data),
      .rsp_tag  (c_rsp_tag),
      .rsp_last (c_rsp_last),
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
      .clear    (cnt_clear),
      .cmd_ev,
      .col_first,
      .row_first,
      .occ,
      .req_valid(c_req_valid),
      .req_ready(c_req_ready),
      .rsp_valid(c_rsp_valid),
      .rsp_ready(c_rsp_ready),
      .cnt
  );

endmodule : mc_sim_top
