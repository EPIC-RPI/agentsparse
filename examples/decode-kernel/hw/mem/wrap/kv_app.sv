// Module:     kv_app
// Function:   The kv_app memory task as Vitis HLS generates it from hw/hls/kv_app.cpp (module
//             kv_app_gen_kv_app, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             tok [req/resp]: tok_dout, tok_empty_n, tok_read (FIFO read side);
//             ack [req/resp]: ack_din, ack_full_n, ack_write (FIFO write side);
//             aw [req/resp]: aw_din, aw_full_n, aw_write (FIFO write side);
//             w [req/resp]: w_din, w_full_n, w_write (FIFO write side);
//             b [req/resp]: b_dout, b_empty_n, b_read (FIFO read side)
// Parameters: none

module kv_app #(
    localparam int unsigned CmdW = 128,  // a generated port's width
    localparam int unsigned DoneW = 128,  // a generated port's width
    localparam int unsigned TokW = 257,  // a generated port's width
    localparam int unsigned AckW = 32,  // a generated port's width
    localparam int unsigned AwW = 64,  // a generated port's width
    localparam int unsigned WW = 289,  // a generated port's width
    localparam int unsigned BW = 8  // a generated port's width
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
    input logic [TokW-1:0] tok_dout,
    input logic tok_empty_n,
    output logic tok_read,
    output logic [AckW-1:0] ack_din,
    input logic ack_full_n,
    output logic ack_write,
    output logic [AwW-1:0] aw_din,
    input logic aw_full_n,
    output logic aw_write,
    output logic [WW-1:0] w_din,
    input logic w_full_n,
    output logic w_write,
    input logic [BW-1:0] b_dout,
    input logic b_empty_n,
    output logic b_read
);

  kv_app_gen_kv_app u_core (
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
      .tok_dout(tok_dout),
      .tok_empty_n(tok_empty_n),
      .tok_read(tok_read),
      .ack_din(ack_din),
      .ack_full_n(ack_full_n),
      .ack_write(ack_write),
      .aw_din(aw_din),
      .aw_full_n(aw_full_n),
      .aw_write(aw_write),
      .w_din(w_din),
      .w_full_n(w_full_n),
      .w_write(w_write),
      .b_dout(b_dout),
      .b_empty_n(b_empty_n),
      .b_read(b_read)
  );

endmodule
