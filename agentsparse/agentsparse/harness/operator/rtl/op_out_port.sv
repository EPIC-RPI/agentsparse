// Module:     op_out_port
// Function:   The shell's output side: op_out_gate keeps the output inside its region
//             and marks the drain's last beat, the drain writer (mp_drain) writes the
//             beats in order through the AXI write master (port out).
// Golden:     none (structural)
// Latency:    as op_out_gate and mp_drain: a burst starts 1 cycle after its beats are
//             buffered
// Interfaces: start, frames, out_base, out_bytes (call control); u_valid/u_ready/
//             u_data/u_last (the unit's output); m_aw*, m_w*, m_b* (AXI4 write master);
//             idle (nothing buffered, every burst acknowledged)
// Parameters: ADDR_W, BEAT_W, BEAT_BYTES, AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W, FRAMES_W,
//             OPND_BYTES_W
`include "mp_params.svh"
`include "op_params.svh"

module op_out_port (
    input logic clk,
    input logic rst_n,

    input logic                        start,
    input logic [    `OP_FRAMES_W-1:0] frames,
    input logic [      `MP_ADDR_W-1:0] out_base,
    input logic [`OP_OPND_BYTES_W-1:0] out_bytes,

    input  logic                  u_valid,
    output logic                  u_ready,
    input  logic [`MP_BEAT_W-1:0] u_data,
    input  logic                  u_last,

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
    output logic                       m_bready,

    output logic idle
);

  logic d_valid, d_ready, d_last;  // gated output to the drain
  logic [`MP_BEAT_W-1:0] d_data;

  op_out_gate u_gate (
      .clk,
      .rst_n,
      .start,
      .frames,
      .out_bytes,
      .u_valid,
      .u_ready,
      .u_data,
      .u_last,
      .d_valid,
      .d_ready,
      .d_data,
      .d_last
  );

  mp_drain u_drain (
      .clk,
      .rst_n,
      .start,
      .out_base,
      .in_valid(d_valid),
      .in_ready(d_ready),
      .in_data (d_data),
      .in_last (d_last),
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
      .m_bready,
      .idle
  );

endmodule : op_out_port
