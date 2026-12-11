// Module:     kv_mem
// Function:   The kv_mem memory task as Vitis HLS generates it from hw/hls/kv_mem.cpp (module
//             kv_mem_gen_kv_mem, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             mreq [req/resp]: mreq_dout, mreq_empty_n, mreq_read (FIFO read side);
//             mrsp [req/resp]: mrsp_din, mrsp_full_n, mrsp_write (FIFO write side);
//             aw [req/resp]: aw_dout, aw_empty_n, aw_read (FIFO read side);
//             w [req/resp]: w_dout, w_empty_n, w_read (FIFO read side);
//             b [req/resp]: b_din, b_full_n, b_write (FIFO write side);
//             mdone [req/resp]: mdone_din, mdone_full_n, mdone_write (FIFO write side);
//             mem_ra [req/resp]: mem_ra_din, mem_ra_full_n, mem_ra_write (FIFO write side);
//             mem_rd [req/resp]: mem_rd_dout, mem_rd_empty_n, mem_rd_read (FIFO read side);
//             mem_wa [req/resp]: mem_wa_din, mem_wa_full_n, mem_wa_write (FIFO write side);
//             mem_wd [req/resp]: mem_wd_din, mem_wd_full_n, mem_wd_write (FIFO write side);
//             mem_wr [req/resp]: mem_wr_dout, mem_wr_empty_n, mem_wr_read (FIFO read side);
//             scalars [static]: kv_bytes
// Parameters: none

module kv_mem #(
    localparam int unsigned MreqW = 72,  // a generated port's width
    localparam int unsigned MrspW = 259,  // a generated port's width
    localparam int unsigned AwW = 64,  // a generated port's width
    localparam int unsigned WW = 289,  // a generated port's width
    localparam int unsigned BW = 8,  // a generated port's width
    localparam int unsigned MdoneW = 128,  // a generated port's width
    localparam int unsigned MemRaW = 64,  // a generated port's width
    localparam int unsigned MemRdW = 256,  // a generated port's width
    localparam int unsigned MemWaW = 64,  // a generated port's width
    localparam int unsigned MemWdW = 256,  // a generated port's width
    localparam int unsigned MemWrW = 8,  // a generated port's width
    localparam int unsigned KvBytesW = 64  // a generated port's width
) (
    input logic clk,
    input logic rst_n,
    input logic blk_start,
    output logic blk_done,
    output logic blk_idle,
    output logic blk_accept,
    input logic [MreqW-1:0] mreq_dout,
    input logic mreq_empty_n,
    output logic mreq_read,
    output logic [MrspW-1:0] mrsp_din,
    input logic mrsp_full_n,
    output logic mrsp_write,
    input logic [AwW-1:0] aw_dout,
    input logic aw_empty_n,
    output logic aw_read,
    input logic [WW-1:0] w_dout,
    input logic w_empty_n,
    output logic w_read,
    output logic [BW-1:0] b_din,
    input logic b_full_n,
    output logic b_write,
    output logic [MdoneW-1:0] mdone_din,
    input logic mdone_full_n,
    output logic mdone_write,
    output logic [MemRaW-1:0] mem_ra_din,
    input logic mem_ra_full_n,
    output logic mem_ra_write,
    input logic [MemRdW-1:0] mem_rd_dout,
    input logic mem_rd_empty_n,
    output logic mem_rd_read,
    output logic [MemWaW-1:0] mem_wa_din,
    input logic mem_wa_full_n,
    output logic mem_wa_write,
    output logic [MemWdW-1:0] mem_wd_din,
    input logic mem_wd_full_n,
    output logic mem_wd_write,
    input logic [MemWrW-1:0] mem_wr_dout,
    input logic mem_wr_empty_n,
    output logic mem_wr_read,
    input logic [KvBytesW-1:0] kv_bytes
);

  kv_mem_gen_kv_mem u_core (
      .ap_clk(clk),
      .ap_rst_n(rst_n),
      .ap_start(blk_start),
      .ap_done(blk_done),
      .ap_idle(blk_idle),
      .ap_ready(blk_accept),
      .mreq_dout(mreq_dout),
      .mreq_empty_n(mreq_empty_n),
      .mreq_read(mreq_read),
      .mrsp_din(mrsp_din),
      .mrsp_full_n(mrsp_full_n),
      .mrsp_write(mrsp_write),
      .aw_dout(aw_dout),
      .aw_empty_n(aw_empty_n),
      .aw_read(aw_read),
      .w_dout(w_dout),
      .w_empty_n(w_empty_n),
      .w_read(w_read),
      .b_din(b_din),
      .b_full_n(b_full_n),
      .b_write(b_write),
      .mdone_din(mdone_din),
      .mdone_full_n(mdone_full_n),
      .mdone_write(mdone_write),
      .mem_ra_din(mem_ra_din),
      .mem_ra_full_n(mem_ra_full_n),
      .mem_ra_write(mem_ra_write),
      .mem_rd_dout(mem_rd_dout),
      .mem_rd_empty_n(mem_rd_empty_n),
      .mem_rd_read(mem_rd_read),
      .mem_wa_din(mem_wa_din),
      .mem_wa_full_n(mem_wa_full_n),
      .mem_wa_write(mem_wa_write),
      .mem_wd_din(mem_wd_din),
      .mem_wd_full_n(mem_wd_full_n),
      .mem_wd_write(mem_wd_write),
      .mem_wr_dout(mem_wr_dout),
      .mem_wr_empty_n(mem_wr_empty_n),
      .mem_wr_read(mem_wr_read),
      .kv_bytes(kv_bytes)
  );

endmodule
