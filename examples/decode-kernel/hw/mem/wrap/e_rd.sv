// Module:     e_rd
// Function:   The e_rd memory task as Vitis HLS generates it from hw/hls/e_rd.cpp (module
//             e_rd_gen_e_rd, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             row [req/resp]: row_din, row_full_n, row_write (FIFO write side);
//             tokin [req/resp]: tokin_din, tokin_full_n, tokin_write (FIFO write side);
//             emb_ra [req/resp]: emb_ra_din, emb_ra_full_n, emb_ra_write (FIFO write side);
//             emb_rd [req/resp]: emb_rd_dout, emb_rd_empty_n, emb_rd_read (FIFO read side);
//             tok_ra [req/resp]: tok_ra_din, tok_ra_full_n, tok_ra_write (FIFO write side);
//             tok_rd [req/resp]: tok_rd_dout, tok_rd_empty_n, tok_rd_read (FIFO read side)
// Parameters: none

module e_rd #(
    localparam int unsigned CmdW = 128,  // a generated port's width
    localparam int unsigned DoneW = 128,  // a generated port's width
    localparam int unsigned RowW = 257,  // a generated port's width
    localparam int unsigned TokinW = 32,  // a generated port's width
    localparam int unsigned EmbRaW = 64,  // a generated port's width
    localparam int unsigned EmbRdW = 256,  // a generated port's width
    localparam int unsigned TokRaW = 64,  // a generated port's width
    localparam int unsigned TokRdW = 32  // a generated port's width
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
    output logic [RowW-1:0] row_din,
    input logic row_full_n,
    output logic row_write,
    output logic [TokinW-1:0] tokin_din,
    input logic tokin_full_n,
    output logic tokin_write,
    output logic [EmbRaW-1:0] emb_ra_din,
    input logic emb_ra_full_n,
    output logic emb_ra_write,
    input logic [EmbRdW-1:0] emb_rd_dout,
    input logic emb_rd_empty_n,
    output logic emb_rd_read,
    output logic [TokRaW-1:0] tok_ra_din,
    input logic tok_ra_full_n,
    output logic tok_ra_write,
    input logic [TokRdW-1:0] tok_rd_dout,
    input logic tok_rd_empty_n,
    output logic tok_rd_read
);

  e_rd_gen_e_rd u_core (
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
      .row_din(row_din),
      .row_full_n(row_full_n),
      .row_write(row_write),
      .tokin_din(tokin_din),
      .tokin_full_n(tokin_full_n),
      .tokin_write(tokin_write),
      .emb_ra_din(emb_ra_din),
      .emb_ra_full_n(emb_ra_full_n),
      .emb_ra_write(emb_ra_write),
      .emb_rd_dout(emb_rd_dout),
      .emb_rd_empty_n(emb_rd_empty_n),
      .emb_rd_read(emb_rd_read),
      .tok_ra_din(tok_ra_din),
      .tok_ra_full_n(tok_ra_full_n),
      .tok_ra_write(tok_ra_write),
      .tok_rd_dout(tok_rd_dout),
      .tok_rd_empty_n(tok_rd_empty_n),
      .tok_rd_read(tok_rd_read)
  );

endmodule
