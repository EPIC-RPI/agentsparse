// Module:     p_wr
// Function:   The p_wr memory task as Vitis HLS generates it from hw/hls/p_wr.cpp (module
//             p_wr_gen_p_wr, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             pr_h [req/resp]: pr_h_dout, pr_h_empty_n, pr_h_read (FIFO read side);
//             pr_tap [req/resp]: pr_tap_dout, pr_tap_empty_n, pr_tap_read (FIFO read side);
//             pr_q [req/resp]: pr_q_dout, pr_q_empty_n, pr_q_read (FIFO read side);
//             pr_tok [req/resp]: pr_tok_dout, pr_tok_empty_n, pr_tok_read (FIFO read side);
//             pr_tokin [req/resp]: pr_tokin_dout, pr_tokin_empty_n, pr_tokin_read (FIFO read side);
//             dump_wa [req/resp]: dump_wa_din, dump_wa_full_n, dump_wa_write (FIFO write side);
//             dump_wd [req/resp]: dump_wd_din, dump_wd_full_n, dump_wd_write (FIFO write side);
//             dump_wr [req/resp]: dump_wr_dout, dump_wr_empty_n, dump_wr_read (FIFO read side);
//             scalars [static]: probe
// Parameters: none

module p_wr #(
    localparam int unsigned CmdW = 128,  // a generated port's width
    localparam int unsigned DoneW = 128,  // a generated port's width
    localparam int unsigned PrHW = 513,  // a generated port's width
    localparam int unsigned PrTapW = 257,  // a generated port's width
    localparam int unsigned PrQW = 257,  // a generated port's width
    localparam int unsigned PrTokW = 256,  // a generated port's width
    localparam int unsigned PrTokinW = 32,  // a generated port's width
    localparam int unsigned DumpWaW = 64,  // a generated port's width
    localparam int unsigned DumpWdW = 256,  // a generated port's width
    localparam int unsigned DumpWrW = 8,  // a generated port's width
    localparam int unsigned ProbeW = 32  // a generated port's width
) (
    input logic clk,
    input logic rst_n,
    input logic blk_start,
    output logic blk_done,
    output logic blk_idle,
    output logic blk_accept,
    input logic [CmdW-1:0] cmd_dout,
    input logic cmd_empty_n,
    output logic cmd_read,
    output logic [DoneW-1:0] done_din,
    input logic done_full_n,
    output logic done_write,
    input logic [PrHW-1:0] pr_h_dout,
    input logic pr_h_empty_n,
    output logic pr_h_read,
    input logic [PrTapW-1:0] pr_tap_dout,
    input logic pr_tap_empty_n,
    output logic pr_tap_read,
    input logic [PrQW-1:0] pr_q_dout,
    input logic pr_q_empty_n,
    output logic pr_q_read,
    input logic [PrTokW-1:0] pr_tok_dout,
    input logic pr_tok_empty_n,
    output logic pr_tok_read,
    input logic [PrTokinW-1:0] pr_tokin_dout,
    input logic pr_tokin_empty_n,
    output logic pr_tokin_read,
    output logic [DumpWaW-1:0] dump_wa_din,
    input logic dump_wa_full_n,
    output logic dump_wa_write,
    output logic [DumpWdW-1:0] dump_wd_din,
    input logic dump_wd_full_n,
    output logic dump_wd_write,
    input logic [DumpWrW-1:0] dump_wr_dout,
    input logic dump_wr_empty_n,
    output logic dump_wr_read,
    input logic [ProbeW-1:0] probe
);

  p_wr_gen_p_wr u_core (
      .ap_clk(clk),
      .ap_rst_n(rst_n),
      .ap_start(blk_start),
      .ap_done(blk_done),
      .ap_idle(blk_idle),
      .ap_ready(blk_accept),
      .cmd_dout(cmd_dout),
      .cmd_empty_n(cmd_empty_n),
      .cmd_read(cmd_read),
      .done_din(done_din),
      .done_full_n(done_full_n),
      .done_write(done_write),
      .pr_h_dout(pr_h_dout),
      .pr_h_empty_n(pr_h_empty_n),
      .pr_h_read(pr_h_read),
      .pr_tap_dout(pr_tap_dout),
      .pr_tap_empty_n(pr_tap_empty_n),
      .pr_tap_read(pr_tap_read),
      .pr_q_dout(pr_q_dout),
      .pr_q_empty_n(pr_q_empty_n),
      .pr_q_read(pr_q_read),
      .pr_tok_dout(pr_tok_dout),
      .pr_tok_empty_n(pr_tok_empty_n),
      .pr_tok_read(pr_tok_read),
      .pr_tokin_dout(pr_tokin_dout),
      .pr_tokin_empty_n(pr_tokin_empty_n),
      .pr_tokin_read(pr_tokin_read),
      .dump_wa_din(dump_wa_din),
      .dump_wa_full_n(dump_wa_full_n),
      .dump_wa_write(dump_wa_write),
      .dump_wd_din(dump_wd_din),
      .dump_wd_full_n(dump_wd_full_n),
      .dump_wd_write(dump_wd_write),
      .dump_wr_dout(dump_wr_dout),
      .dump_wr_empty_n(dump_wr_empty_n),
      .dump_wr_read(dump_wr_read),
      .probe(probe)
  );

endmodule
