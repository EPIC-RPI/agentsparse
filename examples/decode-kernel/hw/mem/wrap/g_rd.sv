// Module:     g_rd
// Function:   The g_rd memory task as Vitis HLS generates it from hw/hls/g_rd.cpp (module
//             g_rd_gen_g_rd, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             cmd [req/resp]: cmd_dout, cmd_empty_n, cmd_read (FIFO read side);
//             done [req/resp]: done_din, done_full_n, done_write (FIFO write side);
//             mem_ra [req/resp]: mem_ra_din, mem_ra_full_n, mem_ra_write (FIFO write side);
//             mem_rd [req/resp]: mem_rd_dout, mem_rd_empty_n, mem_rd_read (FIFO read side);
//             gain [req/resp]: gain_din, gain_full_n, gain_write (FIFO write side)
// Parameters: none

module g_rd #(
    localparam int unsigned CmdW = 128,  // a generated port's width
    localparam int unsigned DoneW = 128,  // a generated port's width
    localparam int unsigned MemRaW = 64,  // a generated port's width
    localparam int unsigned MemRdW = 256,  // a generated port's width
    localparam int unsigned GainW = 513  // a generated port's width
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
    output logic [MemRaW-1:0] mem_ra_din,
    input logic mem_ra_full_n,
    output logic mem_ra_write,
    input logic [MemRdW-1:0] mem_rd_dout,
    input logic mem_rd_empty_n,
    output logic mem_rd_read,
    output logic [GainW-1:0] gain_din,
    input logic gain_full_n,
    output logic gain_write
);

  g_rd_gen_g_rd u_core (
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
      .mem_ra_din(mem_ra_din),
      .mem_ra_full_n(mem_ra_full_n),
      .mem_ra_write(mem_ra_write),
      .mem_rd_dout(mem_rd_dout),
      .mem_rd_empty_n(mem_rd_empty_n),
      .mem_rd_read(mem_rd_read),
      .gain_din(gain_din),
      .gain_full_n(gain_full_n),
      .gain_write(gain_write)
  );

endmodule
