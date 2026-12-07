// Module:     op_wr_pair
// Function:   Test top: op_wr_sr_gate in front of op_wr_adapter, as the kernel wires them
//             (kernel.py _write_block with soft reset), so both property files run live
//             on the stream between them (tests/test_operator_wr_sr_gate.py).
// Golden:     none (structural)
// Latency:    as op_wr_sr_gate and op_wr_adapter
// Interfaces: hold [level]: hold; u_wr [stream]: u_wr_valid, u_wr_ready, u_wr_addr,
//             u_wr_beats; u_wd [stream]: u_wr_dvalid, u_wr_dready, u_wr_data, u_wr_dstrb,
//             u_wr_dlast; pending [level]: wr_pending; quiet [level]: quiet;
//             AXI AW [stream]: m_aw*; AXI W [stream]: m_w*; AXI B [stream]: m_bvalid, m_bready
// Parameters: ADDR_W, BEATS_W, BEAT_W, BEAT_BYTES, WR_PEND_W, AXI_LEN_W, AXI_SIZE_W,
//             AXI_BURST_W
`include "mp_params.svh"
`include "op_wr_params.svh"

module op_wr_pair (
    input logic clk,
    input logic rst_n,
    input logic hold,

    input  logic                      u_wr_valid,
    output logic                      u_wr_ready,
    input  logic [    `MP_ADDR_W-1:0] u_wr_addr,
    input  logic [   `MP_BEATS_W-1:0] u_wr_beats,
    input  logic                      u_wr_dvalid,
    output logic                      u_wr_dready,
    input  logic [    `MP_BEAT_W-1:0] u_wr_data,
    input  logic [`MP_BEAT_BYTES-1:0] u_wr_dstrb,
    input  logic                      u_wr_dlast,
    output logic [ `OP_WR_PEND_W-1:0] wr_pending,
    output logic                      quiet,

    output logic                       m_awvalid,
    input  logic                       m_awready,
    output logic [     `MP_ADDR_W-1:0] m_awaddr,
    output logic [  `MP_AXI_LEN_W-1:0] m_awlen,
    output logic [ `MP_AXI_SIZE_W-1:0] m_awsize,
    output logic [`MP_AXI_BURST_W-1:0] m_awburst,
    output logic                       m_wvalid,
    input  logic                       m_wready,
    output logic [     `MP_BEAT_W-1:0] m_wdata,
    output logic [ `MP_BEAT_BYTES-1:0] m_wstrb,
    output logic                       m_wlast,
    input  logic                       m_bvalid,
    output logic                       m_bready
);

  logic g_wr_valid, g_wr_ready, g_wr_dvalid, g_wr_dready, g_wr_dlast;
  logic [`MP_ADDR_W-1:0] g_wr_addr;
  logic [`MP_BEATS_W-1:0] g_wr_beats;
  logic [`MP_BEAT_W-1:0] g_wr_data;
  logic [`MP_BEAT_BYTES-1:0] g_wr_dstrb;

  op_wr_sr_gate u_gate (
      .clk,
      .rst_n,
      .hold,
      .u_wr_valid,
      .u_wr_ready,
      .u_wr_addr,
      .u_wr_beats,
      .wr_valid   (g_wr_valid),
      .wr_ready   (g_wr_ready),
      .wr_addr    (g_wr_addr),
      .wr_beats   (g_wr_beats),
      .u_wr_dvalid,
      .u_wr_dready,
      .u_wr_data,
      .u_wr_dstrb,
      .u_wr_dlast,
      .wr_dvalid  (g_wr_dvalid),
      .wr_dready  (g_wr_dready),
      .wr_data    (g_wr_data),
      .wr_dstrb   (g_wr_dstrb),
      .wr_dlast   (g_wr_dlast),
      .wr_pending,
      .quiet
  );

  op_wr_adapter u_adapter (
      .clk,
      .rst_n,
      .wr_valid (g_wr_valid),
      .wr_ready (g_wr_ready),
      .wr_addr  (g_wr_addr),
      .wr_beats (g_wr_beats),
      .wr_dvalid(g_wr_dvalid),
      .wr_dready(g_wr_dready),
      .wr_data  (g_wr_data),
      .wr_dstrb (g_wr_dstrb),
      .wr_dlast (g_wr_dlast),
      .wr_pending,
      .m_awvalid,
      .m_awready,
      .m_awaddr,
      .m_awlen,
      .m_awsize,
      .m_awburst,
      .m_wvalid,
      .m_wready,
      .m_wdata,
      .m_wstrb,
      .m_wlast,
      .m_bvalid,
      .m_bready
  );

endmodule : op_wr_pair
