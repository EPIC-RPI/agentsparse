// Module:     d_qkv
// Function:   The d_qkv task as Vitis HLS generates it from hw/hls/d_qkv.cpp (module
//             d_qkv_gen_d_qkv, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock and the block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out), the arrays of streams as <s>_<i>.
//             Wiring only, for the shape N_KV = 2, N_ENG = 2 (toy-D; another shape names
//             other ports and needs its own wrapper: the generate check below stops it).
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             qkv_r [req/resp]: qkv_r_dout, qkv_r_empty_n, qkv_r_read (FIFO read side);
//             kvtab_rd [req/resp]: kvtab_rd_dout, kvtab_rd_empty_n, kvtab_rd_read (FIFO read side);
//             kv_tok_0 [req/resp]: kv_tok_0_din, kv_tok_0_full_n, kv_tok_0_write (FIFO write side);
//             kv_tok_1 [req/resp]: kv_tok_1_din, kv_tok_1_full_n, kv_tok_1_write (FIFO write side);
//             kv_ack_0 [req/resp]: kv_ack_0_dout, kv_ack_0_empty_n, kv_ack_0_read (FIFO read side);
//             kv_ack_1 [req/resp]: kv_ack_1_dout, kv_ack_1_empty_n, kv_ack_1_read (FIFO read side);
//             frame_0 [req/resp]: frame_0_din, frame_0_full_n, frame_0_write (FIFO write side);
//             frame_1 [req/resp]: frame_1_din, frame_1_full_n, frame_1_write (FIFO write side);
//             asig [req/resp]: asig_din, asig_full_n, asig_write (FIFO write side);
//             pr_q [req/resp]: pr_q_din, pr_q_full_n, pr_q_write (FIFO write side)
// Parameters: W_E, N_KV, N_ENG

`include "params.svh"

module d_qkv #(
    localparam int unsigned CmdW = 128,  // S1 command and S2 done words
    localparam int unsigned VecW = 32 * `W_E + 1,  // S16: W_E binary32 lanes and last
    localparam int unsigned KwW = 257,  // S17, S22, S31, S40: a beat and last
    localparam int unsigned AckW = 32  // S18 and S28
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
    input logic [VecW-1:0] qkv_r_dout,
    input logic qkv_r_empty_n,
    output logic qkv_r_read,
    input logic [KwW-1:0] kvtab_rd_dout,
    input logic kvtab_rd_empty_n,
    output logic kvtab_rd_read,
    output logic [KwW-1:0] kv_tok_0_din,
    input logic kv_tok_0_full_n,
    output logic kv_tok_0_write,
    output logic [KwW-1:0] kv_tok_1_din,
    input logic kv_tok_1_full_n,
    output logic kv_tok_1_write,
    input logic [AckW-1:0] kv_ack_0_dout,
    input logic kv_ack_0_empty_n,
    output logic kv_ack_0_read,
    input logic [AckW-1:0] kv_ack_1_dout,
    input logic kv_ack_1_empty_n,
    output logic kv_ack_1_read,
    output logic [KwW-1:0] frame_0_din,
    input logic frame_0_full_n,
    output logic frame_0_write,
    output logic [KwW-1:0] frame_1_din,
    input logic frame_1_full_n,
    output logic frame_1_write,
    output logic [AckW-1:0] asig_din,
    input logic asig_full_n,
    output logic asig_write,
    output logic [KwW-1:0] pr_q_din,
    input logic pr_q_full_n,
    output logic pr_q_write
);

  if (`N_KV != 2 || `N_ENG != 2) begin : g_shape
    $error("d_qkv wrapper: written for N_KV = 2, N_ENG = 2");
  end

  d_qkv_gen_d_qkv u_core (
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
      .qkv_r_dout(qkv_r_dout),
      .qkv_r_empty_n(qkv_r_empty_n),
      .qkv_r_read(qkv_r_read),
      .kvtab_rd_dout(kvtab_rd_dout),
      .kvtab_rd_empty_n(kvtab_rd_empty_n),
      .kvtab_rd_read(kvtab_rd_read),
      .kv_tok_0_din(kv_tok_0_din),
      .kv_tok_0_full_n(kv_tok_0_full_n),
      .kv_tok_0_write(kv_tok_0_write),
      .kv_tok_1_din(kv_tok_1_din),
      .kv_tok_1_full_n(kv_tok_1_full_n),
      .kv_tok_1_write(kv_tok_1_write),
      .kv_ack_0_dout(kv_ack_0_dout),
      .kv_ack_0_empty_n(kv_ack_0_empty_n),
      .kv_ack_0_read(kv_ack_0_read),
      .kv_ack_1_dout(kv_ack_1_dout),
      .kv_ack_1_empty_n(kv_ack_1_empty_n),
      .kv_ack_1_read(kv_ack_1_read),
      .frame_0_din(frame_0_din),
      .frame_0_full_n(frame_0_full_n),
      .frame_0_write(frame_0_write),
      .frame_1_din(frame_1_din),
      .frame_1_full_n(frame_1_full_n),
      .frame_1_write(frame_1_write),
      .asig_din(asig_din),
      .asig_full_n(asig_full_n),
      .asig_write(asig_write),
      .pr_q_din(pr_q_din),
      .pr_q_full_n(pr_q_full_n),
      .pr_q_write(pr_q_write)
  );

endmodule
