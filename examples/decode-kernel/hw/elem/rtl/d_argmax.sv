// Module:     d_argmax
// Function:   The d_argmax task as Vitis HLS generates it from hw/hls/d_argmax.cpp (module
//             d_argmax_gen_d_argmax, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock and the block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n,
//             <s>_read in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             y_logit [req/resp]: y_logit_dout, y_logit_empty_n, y_logit_read (FIFO read side);
//             pr_tok [req/resp]: pr_tok_din, pr_tok_full_n, pr_tok_write (FIFO write side)
// Parameters: W_E

`include "params.svh"

module d_argmax #(
    localparam int unsigned CmdW = 128,  // S1 command and S2 done words
    localparam int unsigned TokW = 256,  // S32 pr_tok word
    localparam int unsigned VecW = 32 * `W_E + 1  // a vector word: W_E binary32 lanes and last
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
    input logic [VecW-1:0] y_logit_dout,
    input logic y_logit_empty_n,
    output logic y_logit_read,
    output logic [TokW-1:0] pr_tok_din,
    input logic pr_tok_full_n,
    output logic pr_tok_write
);

  d_argmax_gen_d_argmax u_core (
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
      .y_logit_dout(y_logit_dout),
      .y_logit_empty_n(y_logit_empty_n),
      .y_logit_read(y_logit_read),
      .pr_tok_din(pr_tok_din),
      .pr_tok_full_n(pr_tok_full_n),
      .pr_tok_write(pr_tok_write)
  );

endmodule
