// Module:     d_norm
// Function:   The d_norm task as Vitis HLS generates it from hw/hls/d_norm.cpp (module
//             d_norm_gen_d_norm, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock and the block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n,
//             <s>_read in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             h [req/resp]: h_dout, h_empty_n, h_read (FIFO read side);
//             gain [req/resp]: gain_dout, gain_empty_n, gain_read (FIFO read side);
//             nq [req/resp]: nq_din, nq_full_n, nq_write (FIFO write side)
// Parameters: W_E

`include "params.svh"

module d_norm #(
    localparam int unsigned CmdW = 128,  // S1 command and S2 done words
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
    input logic [VecW-1:0] h_dout,
    input logic h_empty_n,
    output logic h_read,
    input logic [VecW-1:0] gain_dout,
    input logic gain_empty_n,
    output logic gain_read,
    output logic [VecW-1:0] nq_din,
    input logic nq_full_n,
    output logic nq_write
);

  d_norm_gen_d_norm u_core (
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
      .h_dout(h_dout),
      .h_empty_n(h_empty_n),
      .h_read(h_read),
      .gain_dout(gain_dout),
      .gain_empty_n(gain_empty_n),
      .gain_read(gain_read),
      .nq_din(nq_din),
      .nq_full_n(nq_full_n),
      .nq_write(nq_write)
  );

endmodule
