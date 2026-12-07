// Module:     mp_datapath
// Function:   The memory-path data movement around a unit: the read adapter (unit requests
//             to AXI reads), the consumer (sink, drain or throttled), the drain writer
//             (AXI writes, OUT_W beats serialised to BEAT_W) and the output checksum.
// Golden:     none (structural)
// Latency:    as its children: request -> ARVALID 1 cycle, RVALID -> rsp_valid 1 cycle;
//             drain mode takes an OUT_W beat in OUT_BEATS cycles
// Interfaces: start [pulse]: start;
//             run [level]: run;
//             job config [static]: mode, pattern, out_base;
//             req [stream]: req_* (unit-side requests);
//             rsp [stream]: rsp_* (unit-side responses);
//             out [stream]: out_valid, out_ready, out_data, out_last (unit output);
//             AXI AR [stream]: m_ar*;
//             AXI R [stream]: m_r*;
//             AXI AW [stream]: m_aw*;
//             AXI W [stream]: m_w*;
//             AXI B [stream]: m_b*;
//             out event [pulse]: out_fire (counter event);
//             status [level]: occupancy, checksum, drain_idle, csum_idle
// Parameters: BEAT_W, BEAT_BYTES, BEATS_W, TAG_W, ADDR_W, OCC_W, PATTERN_W, CSUM_W,
//             AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W, OUT_W
`include "mp_params.svh"

module mp_datapath (
    input logic clk,
    input logic rst_n,

    input logic                     start,
    input logic                     run,
    input logic [              1:0] mode,
    input logic [`MP_PATTERN_W-1:0] pattern,
    input logic [   `MP_ADDR_W-1:0] out_base,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MP_ADDR_W-1:0] req_addr,
    input  logic [`MP_BEATS_W-1:0] req_beats,
    input  logic [  `MP_TAG_W-1:0] req_tag,
    output logic                   rsp_valid,
    input  logic                   rsp_ready,
    output logic [ `MP_BEAT_W-1:0] rsp_data,
    output logic [  `MP_TAG_W-1:0] rsp_tag,
    output logic                   rsp_last,
    input  logic                   out_valid,
    output logic                   out_ready,
    input  logic [  `MP_OUT_W-1:0] out_data,
    input  logic                   out_last,

    output logic                       m_arvalid,
    input  logic                       m_arready,
    output logic [     `MP_ADDR_W-1:0] m_araddr,
    output logic [  `MP_AXI_LEN_W-1:0] m_arlen,
    output logic [      `MP_TAG_W-1:0] m_arid,
    output logic [ `MP_AXI_SIZE_W-1:0] m_arsize,
    output logic [`MP_AXI_BURST_W-1:0] m_arburst,
    input  logic                       m_rvalid,
    output logic                       m_rready,
    input  logic [     `MP_BEAT_W-1:0] m_rdata,
    input  logic [      `MP_TAG_W-1:0] m_rid,
    input  logic                       m_rlast,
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

    output logic [ `MP_OCC_W-1:0] occupancy,
    output logic                  out_fire,
    output logic [`MP_CSUM_W-1:0] checksum,
    output logic                  drain_idle,
    output logic                  csum_idle
);

  logic drain_valid, drain_ready, drain_last;  // output beats to the drain (OUT_W)
  logic [`MP_OUT_W-1:0] drain_data;
  logic wr_valid, wr_ready, wr_last;  // the same, serialised to BEAT_W for the write-back
  logic [`MP_BEAT_W-1:0] wr_data;

  mp_rd_adapter u_adapter (
      .clk,
      .rst_n,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats,
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .m_arvalid,
      .m_arready,
      .m_araddr,
      .m_arlen,
      .m_arid,
      .m_arsize,
      .m_arburst,
      .m_rvalid,
      .m_rready,
      .m_rdata,
      .m_rid,
      .m_rlast,
      .occupancy
  );

  mp_consumer u_consumer (
      .clk,
      .rst_n,
      .mode,
      .pattern,
      .start,
      .run,
      .in_valid(out_valid),
      .in_ready(out_ready),
      .in_data (out_data),
      .in_last (out_last),
      .drain_valid,
      .drain_ready,
      .drain_data,
      .drain_last,
      .accept  (out_fire)
  );

  asp_width #(
      .IN_W (`MP_OUT_W),
      .OUT_W(`MP_BEAT_W)
  ) u_serial (
      .clk,
      .rst_n,
      .in_valid (drain_valid),
      .in_ready (drain_ready),
      .in_data  (drain_data),
      .in_last  (drain_last),
      .out_valid(wr_valid),
      .out_ready(wr_ready),
      .out_data (wr_data),
      .out_last (wr_last)
  );

  mp_drain u_drain (
      .clk,
      .rst_n,
      .start,
      .out_base,
      .in_valid(wr_valid),
      .in_ready(wr_ready),
      .in_data (wr_data),
      .in_last (wr_last),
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
      .idle    (drain_idle)
  );

  mp_checksum u_checksum (
      .clk,
      .rst_n,
      .clear     (start),
      .beat_valid(out_fire),
      .beat_data (out_data),
      .checksum,
      .idle      (csum_idle)
  );

endmodule : mp_datapath
