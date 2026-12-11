// Module:     d_quant
// Function:   The d_quant task as Vitis HLS generates it from hw/hls/d_quant.cpp (module
//             d_quant_gen_d_quant, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock and the block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n,
//             <s>_read in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             nq [req/resp]: nq_dout, nq_empty_n, nq_read (FIFO read side);
//             aq [req/resp]: aq_dout, aq_empty_n, aq_read (FIFO read side);
//             mh [req/resp]: mh_dout, mh_empty_n, mh_read (FIFO read side);
//             xq [req/resp]: xq_din, xq_full_n, xq_write (FIFO write side);
//             xs [req/resp]: xs_din, xs_full_n, xs_write (FIFO write side);
//             pr_tap [req/resp]: pr_tap_din, pr_tap_full_n, pr_tap_write (FIFO write side)
// Parameters: W_E

`include "params.svh"

module d_quant #(
    localparam int unsigned CmdW = 128,  // S1 command and S2 done words
    localparam int unsigned VecW = 32 * `W_E + 1,  // a vector word: W_E binary32 lanes and last
    localparam int unsigned XqW = 257,  // S8 xq word: 256 data bits and last
    localparam int unsigned XsW = 64  // S9 xs word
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
    output logic [CmdW-1:0] done_din,
    input logic done_full_n,
    output logic done_write,
    input logic [VecW-1:0] nq_dout,
    input logic nq_empty_n,
    output logic nq_read,
    input logic [VecW-1:0] aq_dout,
    input logic aq_empty_n,
    output logic aq_read,
    input logic [VecW-1:0] mh_dout,
    input logic mh_empty_n,
    output logic mh_read,
    output logic [XqW-1:0] xq_din,
    input logic xq_full_n,
    output logic xq_write,
    output logic [XsW-1:0] xs_din,
    input logic xs_full_n,
    output logic xs_write,
    output logic [XqW-1:0] pr_tap_din,
    input logic pr_tap_full_n,
    output logic pr_tap_write
);

  d_quant_gen_d_quant u_core (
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
      .nq_dout(nq_dout),
      .nq_empty_n(nq_empty_n),
      .nq_read(nq_read),
      .aq_dout(aq_dout),
      .aq_empty_n(aq_empty_n),
      .aq_read(aq_read),
      .mh_dout(mh_dout),
      .mh_empty_n(mh_empty_n),
      .mh_read(mh_read),
      .xq_din(xq_din),
      .xq_full_n(xq_full_n),
      .xq_write(xq_write),
      .xs_din(xs_din),
      .xs_full_n(xs_full_n),
      .xs_write(xs_write),
      .pr_tap_din(pr_tap_din),
      .pr_tap_full_n(pr_tap_full_n),
      .pr_tap_write(pr_tap_write)
  );

endmodule
