// Module:     attn_rmux
// Function:   The attn_rmux memory task as Vitis HLS generates it from hw/hls/attn_rmux.cpp (module
//             attn_rmux_gen_attn_rmux, written by `asp regress` into build/<point>/hls/rtl/), with
//             the clock, reset and block-control ports renamed to the house's names; every
//             FIFO port keeps the generated name (ap_fifo: <s>_dout, <s>_empty_n, <s>_read
//             in; <s>_din, <s>_full_n, <s>_write out). Wiring only.
// Golden:     none (structural)
// Latency:    the generated task's: per command as walkthrough.md states, one call a
//             kernel call (blk_start to blk_done)
// Interfaces: block control [req/resp]: blk_start -> blk_done, blk_idle, blk_accept (ap_ctrl_hs: one call a kernel call);
//             areq [req/resp]: areq_dout, areq_empty_n, areq_read (FIFO read side);
//             arsp [req/resp]: arsp_din, arsp_full_n, arsp_write (FIFO write side);
//             mreq_0 [req/resp]: mreq_0_din, mreq_0_full_n, mreq_0_write (FIFO write side);
//             mreq_1 [req/resp]: mreq_1_dout, mreq_1_empty_n, mreq_1_read (FIFO read side);
//             mrsp_0 [req/resp]: mrsp_0_dout, mrsp_0_empty_n, mrsp_0_read (FIFO read side);
//             mrsp_1 [req/resp]: mrsp_1_dout, mrsp_1_empty_n, mrsp_1_read (FIFO read side);
//             rdone [req/resp]: rdone_din, rdone_full_n, rdone_write (FIFO write side);
//             scalars [static]: eng, kv_bytes
// Parameters: none

module attn_rmux #(
    localparam int unsigned AreqW = 72,  // a generated port's width
    localparam int unsigned ArspW = 259,  // a generated port's width
    localparam int unsigned Mreq0W = 72,  // a generated port's width
    localparam int unsigned Mreq1W = 72,  // a generated port's width
    localparam int unsigned Mrsp0W = 259,  // a generated port's width
    localparam int unsigned Mrsp1W = 259,  // a generated port's width
    localparam int unsigned RdoneW = 128,  // a generated port's width
    localparam int unsigned EngW = 32,  // a generated port's width
    localparam int unsigned KvBytesW = 32  // a generated port's width
) (
    input logic clk,
    input logic rst_n,
    input logic blk_start,
    output logic blk_done,
    output logic blk_idle,
    output logic blk_accept,
    input logic [AreqW-1:0] areq_dout,
    input logic areq_empty_n,
    output logic areq_read,
    output logic [ArspW-1:0] arsp_din,
    input logic arsp_full_n,
    output logic arsp_write,
    output logic [Mreq0W-1:0] mreq_0_din,
    input logic mreq_0_full_n,
    output logic mreq_0_write,
    input logic [Mreq1W-1:0] mreq_1_dout,
    input logic mreq_1_empty_n,
    output logic mreq_1_read,
    input logic [Mrsp0W-1:0] mrsp_0_dout,
    input logic mrsp_0_empty_n,
    output logic mrsp_0_read,
    input logic [Mrsp1W-1:0] mrsp_1_dout,
    input logic mrsp_1_empty_n,
    output logic mrsp_1_read,
    output logic [RdoneW-1:0] rdone_din,
    input logic rdone_full_n,
    output logic rdone_write,
    input logic [EngW-1:0] eng,
    input logic [KvBytesW-1:0] kv_bytes
);

  attn_rmux_gen_attn_rmux u_core (
      .ap_clk(clk),
      .ap_rst_n(rst_n),
      .ap_start(blk_start),
      .ap_done(blk_done),
      .ap_idle(blk_idle),
      .ap_ready(blk_accept),
      .areq_dout(areq_dout),
      .areq_empty_n(areq_empty_n),
      .areq_read(areq_read),
      .arsp_din(arsp_din),
      .arsp_full_n(arsp_full_n),
      .arsp_write(arsp_write),
      .mreq_0_din(mreq_0_din),
      .mreq_0_full_n(mreq_0_full_n),
      .mreq_0_write(mreq_0_write),
      .mreq_1_dout(mreq_1_dout),
      .mreq_1_empty_n(mreq_1_empty_n),
      .mreq_1_read(mreq_1_read),
      .mrsp_0_dout(mrsp_0_dout),
      .mrsp_0_empty_n(mrsp_0_empty_n),
      .mrsp_0_read(mrsp_0_read),
      .mrsp_1_dout(mrsp_1_dout),
      .mrsp_1_empty_n(mrsp_1_empty_n),
      .mrsp_1_read(mrsp_1_read),
      .rdone_din(rdone_din),
      .rdone_full_n(rdone_full_n),
      .rdone_write(rdone_write),
      .eng(eng),
      .kv_bytes(kv_bytes)
  );

endmodule
