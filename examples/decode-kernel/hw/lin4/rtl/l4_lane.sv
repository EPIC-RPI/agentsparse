// Module:     l4_lane
// Function:   One lane group of the decode kernel's linear engine: loads an activation
//             vector into its RAM, then for every row of a weight stream emits the exact
//             sum of mantissa-scaled group dot products (block rows) or the two-pass
//             8-bit dot product times m_row (head rows), with the row's metadata and flags.
// Golden:     none (structural)
// Testbench:  tb/l4_lane
// Latency:    1 + SB_DLY + 5 cycles from a row's last weight beat at the port to its
//             o_valid (12 at LANE_PIPE = 2); one weight beat per cycle while at most ROWQ
//             rows are in flight
// Interfaces: config [static]: cfg_port, cfg_nports, cfg_layer, cfg_rows, cfg_rows_en (this
//               group's port, the port count, the run's layer and declared rows; read at
//               the start of a run, the go handshake);
//             go [stream]: go_valid, go_ready (the run's command: the run starts at this
//               handshake once its vector is loaded, and the config is read then;
//               REVISED K1);
//             x [stream]: x_valid, x_ready, x_data, x_last (activation frame, S8);
//             w [stream]: w_valid, w_ready, w_data, w_last (weight frame, S10);
//             o [stream]: o_valid, o_ready, o_data, o_last (one row word a row)
// Parameters: BEAT_W, OUT_W, PORT_W, SITE_W, LAYER_W, ROWS_W, LANES, GROUP, WQ_W, XD_W,
//             PROD_W, GSUM_W, M_W, SCL_W, ACC_W, XRAM_AW, XRAM_W, MRAM_AW, NCODE_W,
//             TREE_R, SB_DLY, ROWQ, SB_W, GS_SIDE_W, ACC_SIDE_W, LANE_PIPE

`include "params.svh"

module l4_lane (
    input logic clk,
    input logic rst_n,

    input logic [ `PORT_W-1:0] cfg_port,
    input logic [ `PORT_W-1:0] cfg_nports,
    input logic [`LAYER_W-1:0] cfg_layer,
    input logic [ `ROWS_W-1:0] cfg_rows,
    input logic                cfg_rows_en,

    input  logic go_valid,
    output logic go_ready,

    input  logic               x_valid,
    output logic               x_ready,
    input  logic [`BEAT_W-1:0] x_data,
    input  logic               x_last,

    input  logic               w_valid,
    output logic               w_ready,
    input  logic [`BEAT_W-1:0] w_data,
    input  logic               w_last,

    output logic              o_valid,
    input  logic              o_ready,
    output logic [`OUT_W-1:0] o_data,
    output logic              o_last
);

  localparam int unsigned MSEL_W = $clog2(`BEAT_W / (2 * `M_W));  // code beats a word
  localparam int unsigned GRP_BITS = `GROUP * `PROD_W;  // one group's products
  localparam int unsigned DESC_W = `M_W + MSEL_W + 7;  // mrow, msel, head, 6 flags
  localparam int unsigned CW = $clog2(`ROWQ + 1);  // credit count bits

  // the registered input streams
  logic rx_valid, rx_ready, rx_last, rw_valid, rw_ready, rw_last;
  logic [`BEAT_W-1:0] rx_data, rw_data, bt_data;
  logic dw_valid, dw_ready, dw_last, run_cut;  // the weight frame after l4_wdrain
  logic [`BEAT_W-1:0] dw_data;
  // loader -> row control, RAM
  logic ld_en, ld_done, x_err, xw_en, run_start;
  logic [`NCODE_W-1:0] ld_n64;
  logic [ `SITE_W-1:0] ld_site;
  logic [`XRAM_AW-1:0] xw_addr, xr_addr;
  logic [`XRAM_W-1:0] xw_data, xr_data;
  // row and run control
  logic credit_ok, hdr_take, row_done, hdr_err, mw_en, sl_valid, sl_lo, sl_zero, o_pop;
  logic count_on, last_row, empty;
  logic [`MRAM_AW-1:0] mw_addr, mr_addr;
  logic [`BEAT_W-1:0] mr_data;
  logic d_first, d_last, d_end, d_frm, d_cnt, d_shift, d_head;
  logic [MSEL_W-1:0] d_msel;
  logic [  `M_W-1:0] d_mrow;
  logic q_valid, q_first, q_last, q_end, q_frm, q_cnt, q_shift, q_head;
  logic [MSEL_W-1:0] q_msel;
  logic [`M_W-1:0] q_mrow, m0, m1, dl_m0, dl_m1;
  logic [CW-1:0] credit_unused;
  // datapath
  logic s_valid, ln_valid, ln_ready_unused, t0_valid_unused, t1_valid_unused;
  logic t0_ready_unused, t1_ready_unused;
  logic [  `LANES*`WQ_W-1:0] s_w;
  logic [`LANES*`PROD_W-1:0] ln_prod;
  logic signed [`GSUM_W-1:0] g0, g1;
  logic dl_valid, dl_first, dl_last, dl_end, dl_frm, dl_cnt, dl_shift;
  logic gs_valid, gs_first, gs_last, gs_end, gs_frm, gs_cnt;
  logic signed [`SCL_W-1:0] gs_val;
  logic r_valid, r_frm, r_end, r_cnt;
  logic signed [`ACC_W-1:0] r_acc;

  l4_rslice u_xin (
      .clk,
      .rst_n,
      .in_valid (x_valid),
      .in_ready (x_ready),
      .in_data  (x_data),
      .in_last  (x_last),
      .out_valid(rx_valid),
      .out_ready(rx_ready),
      .out_data (rx_data),
      .out_last (rx_last)
  );

  l4_rslice u_win (
      .clk,
      .rst_n,
      .in_valid (w_valid),
      .in_ready (w_ready),
      .in_data  (w_data),
      .in_last  (w_last),
      .out_valid(rw_valid),
      .out_ready(rw_ready),
      .out_data (rw_data),
      .out_last (rw_last)
  );

  l4_wdrain u_wdrain (
      .clk,
      .rst_n,
      .u_valid(rw_valid),
      .u_ready(rw_ready),
      .u_data (rw_data),
      .u_last (rw_last),
      .d_valid(dw_valid),
      .d_ready(dw_ready),
      .d_data (dw_data),
      .d_last (dw_last),
      .cut    (run_cut)
  );

  l4_xload u_xload (
      .clk,
      .rst_n,
      .load_en(ld_en),
      .x_valid(rx_valid),
      .x_ready(rx_ready),
      .x_data (rx_data),
      .x_last (rx_last),
      .xw_en,
      .xw_addr,
      .xw_data,
      .done   (ld_done),
      .n64    (ld_n64),
      .site   (ld_site),
      .x_err
  );

  asp_ram_sdp #(
      .AW(`XRAM_AW),
      .DW(`XRAM_W)
  ) u_xram (
      .clk,
      .wr_en  (xw_en),
      .wr_addr(xw_addr),
      .wr_data(xw_data),
      .rd_addr(xr_addr),
      .rd_data(xr_data)
  );

  l4_credit u_credit (
      .clk,
      .rst_n,
      .admit (hdr_take),
      .retire(o_pop),
      .ok    (credit_ok),
      .count (credit_unused)
  );

  l4_runctl u_runctl (
      .clk,
      .rst_n,
      .cfg_rows,
      .cfg_rows_en,
      .run_start(run_start),
      .row_done,
      .count_on,
      .last_row,
      .empty
  );

  l4_hcheck u_hcheck (
      .clk,
      .rst_n,
      .cfg_port,
      .cfg_nports,
      .cfg_layer,
      .site     (ld_site),
      .n64      (ld_n64),
      .run_start(run_start),
      .hdr_take,
      .hdr_word (bt_data),
      .hdr_err
  );

  l4_rowctl u_rowctl (
      .clk,
      .rst_n,
      .go_valid,
      .go_ready,
      .run_start,
      .load_en  (ld_en),
      .load_done(ld_done),
      .x_err,
      .x_wait   (rx_valid),
      .credit_ok,
      .count_on,
      .last_row,
      .empty,
      .hdr_err,
      .w_valid  (dw_valid),
      .w_ready  (dw_ready),
      .w_data   (dw_data),
      .w_last   (dw_last),
      .bt_data,
      .hdr_take,
      .row_done,
      .run_cut,
      .mw_en,
      .mw_addr,
      .xr_addr,
      .mr_addr,
      .sl_valid,
      .sl_lo,
      .sl_zero,
      .d_first,
      .d_last,
      .d_end,
      .d_frm,
      .d_cnt,
      .d_shift,
      .d_msel,
      .d_head,
      .d_mrow
  );

  asp_ram_sdp #(
      .AW(`MRAM_AW),
      .DW(`BEAT_W)
  ) u_mram (
      .clk,
      .wr_en  (mw_en),
      .wr_addr(mw_addr),
      .wr_data(bt_data),
      .rd_addr(mr_addr),
      .rd_data(mr_data)
  );

  l4_slice u_slice (
      .clk,
      .rst_n,
      .in_valid (sl_valid),
      .in_data  (bt_data),
      .in_lo    (sl_lo),
      .in_zero  (sl_zero),
      .out_valid(s_valid),
      .out_w    (s_w)
  );

  // the beat's descriptor, registered beside the RAM reads (one stage)
  l4_delay #(
      .W(DESC_W),
      .D(1)
  ) u_desc (
      .clk,
      .rst_n,
      .in_valid (sl_valid),
      .in_data  ({d_mrow, d_head, d_msel, d_cnt, d_frm, d_end, d_last, d_first, d_shift}),
      .out_valid(q_valid),
      .out_data ({q_mrow, q_head, q_msel, q_cnt, q_frm, q_end, q_last, q_first, q_shift})
  );

  l4_mpick u_mpick (
      .mword(mr_data),
      .msel (q_msel),
      .head (q_head),
      .mrow (q_mrow),
      .m0,
      .m1
  );

  l4_delay u_delay (
      .clk,
      .rst_n,
      .in_valid (q_valid),
      .in_data  ({m1, m0, q_shift, q_cnt, q_frm, q_end, q_last, q_first}),
      .out_valid(dl_valid),
      .out_data ({dl_m1, dl_m0, dl_shift, dl_cnt, dl_frm, dl_end, dl_last, dl_first})
  );

  asp_mac_lanes #(
      .N    (`LANES),
      .AW   (`WQ_W),
      .BW   (`XD_W),
      .ACC_W(`PROD_W),
      .DSP  (1'b0),
      .PIPE (`LANE_PIPE)
  ) u_lanes (
      .clk,
      .rst_n,
      .in_valid (s_valid),
      .in_ready (ln_ready_unused),
      .in_a     (s_w),
      .in_b     (xr_data),
      .in_first (1'b1),
      .in_last  (1'b1),
      .out_valid(ln_valid),
      .out_ready(1'b1),
      .out_acc  (ln_prod)
  );

  asp_adder_tree #(
      .N(`GROUP),
      .W(`PROD_W),
      .R(`TREE_R)
  ) u_tree0 (
      .clk,
      .rst_n,
      .in_valid (ln_valid),
      .in_ready (t0_ready_unused),
      .in_data  (ln_prod[GRP_BITS-1:0]),
      .out_valid(t0_valid_unused),
      .out_ready(1'b1),
      .out_sum  (g0)
  );

  asp_adder_tree #(
      .N(`GROUP),
      .W(`PROD_W),
      .R(`TREE_R)
  ) u_tree1 (
      .clk,
      .rst_n,
      .in_valid (ln_valid),
      .in_ready (t1_ready_unused),
      .in_data  (ln_prod[2*GRP_BITS-1:GRP_BITS]),
      .out_valid(t1_valid_unused),
      .out_ready(1'b1),
      .out_sum  (g1)
  );

  l4_gscale u_gscale (
      .clk,
      .rst_n,
      .in_valid (dl_valid),
      .in_g0    (g0),
      .in_g1    (g1),
      .in_m0    (dl_m0),
      .in_m1    (dl_m1),
      .in_shift (dl_shift),
      .in_side  ({dl_cnt, dl_frm, dl_end, dl_last, dl_first}),
      .out_valid(gs_valid),
      .out_val  (gs_val),
      .out_side ({gs_cnt, gs_frm, gs_end, gs_last, gs_first})
  );

  l4_acc u_acc (
      .clk,
      .rst_n,
      .in_valid(gs_valid),
      .in_first(gs_first),
      .in_last (gs_last),
      .in_side ({gs_cnt, gs_frm, gs_end}),
      .in_val  (gs_val),
      .r_valid,
      .r_acc,
      .r_side  ({r_cnt, r_frm, r_end})
  );

  l4_emit u_emit (
      .clk,
      .rst_n,
      .hdr_take,
      .hdr_word(bt_data),
      .hdr_err,
      .x_err,
      .r_valid,
      .r_acc,
      .r_frm,
      .r_end,
      .r_cnt,
      .o_valid,
      .o_ready,
      .o_data,
      .o_last,
      .o_pop
  );

endmodule : l4_lane
