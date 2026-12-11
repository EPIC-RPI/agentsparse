// Module:     d_rscale
// Function:   The d_rscale task as Vitis HLS generates it from hw/hls/d_rscale.cpp (module
//             d_rscale_gen_d_rscale, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock and the block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n,
//             <s>_read in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             xs [req/resp]: xs_dout, xs_empty_n, xs_read (FIFO read side);
//             acc [req/resp]: acc_dout, acc_empty_n, acc_read (FIFO read side);
//             y_qkv [req/resp]: y_qkv_din, y_qkv_full_n, y_qkv_write (FIFO write side);
//             y_res [req/resp]: y_res_din, y_res_full_n, y_res_write (FIFO write side);
//             y_gu [req/resp]: y_gu_din, y_gu_full_n, y_gu_write (FIFO write side);
//             y_logit [req/resp]: y_logit_din, y_logit_full_n, y_logit_write (FIFO write side)
// Parameters: W_E

`include "params.svh"

module d_rscale #(
    localparam int unsigned AccW = 129,  // S11 acc word: 128 bits and last
    localparam int unsigned CmdW = 128,  // S1 command and S2 done words
    localparam int unsigned VecW = 32 * `W_E + 1,  // a vector word: W_E binary32 lanes and last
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
    input logic [XsW-1:0] xs_dout,
    input logic xs_empty_n,
    output logic xs_read,
    input logic [AccW-1:0] acc_dout,
    input logic acc_empty_n,
    output logic acc_read,
    output logic [VecW-1:0] y_qkv_din,
    input logic y_qkv_full_n,
    output logic y_qkv_write,
    output logic [VecW-1:0] y_res_din,
    input logic y_res_full_n,
    output logic y_res_write,
    output logic [VecW-1:0] y_gu_din,
    input logic y_gu_full_n,
    output logic y_gu_write,
    output logic [VecW-1:0] y_logit_din,
    input logic y_logit_full_n,
    output logic y_logit_write
);

  d_rscale_gen_d_rscale u_core (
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
      .xs_dout(xs_dout),
      .xs_empty_n(xs_empty_n),
      .xs_read(xs_read),
      .acc_dout(acc_dout),
      .acc_empty_n(acc_empty_n),
      .acc_read(acc_read),
      .y_qkv_din(y_qkv_din),
      .y_qkv_full_n(y_qkv_full_n),
      .y_qkv_write(y_qkv_write),
      .y_res_din(y_res_din),
      .y_res_full_n(y_res_full_n),
      .y_res_write(y_res_write),
      .y_gu_din(y_gu_din),
      .y_gu_full_n(y_gu_full_n),
      .y_gu_write(y_gu_write),
      .y_logit_din(y_logit_din),
      .y_logit_full_n(y_logit_full_n),
      .y_logit_write(y_logit_write)
  );

endmodule
