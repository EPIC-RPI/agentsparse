// Module:     op_in_port
// Function:   The shell's input side: the feeder (op_feed) reads the stream operand
//             through its own AXI read adapter (port in) and presents it as the unit's
//             framed input stream.
// Golden:     none (structural)
// Latency:    as op_feed and mp_rd_adapter: request -> ARVALID 1 cycle, RVALID -> input
//             beat 1 cycle
// Interfaces: start, base, nbytes, frame_bytes (call control); in_valid/in_ready/
//             in_data/in_last (to the unit); m_ar*, m_r* (AXI4 read master); ev, beats,
//             occupancy (counter events of the port); idle
// Parameters: ADDR_W, BEAT_W, BEATS_W, TAG_W, OCC_W, AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W,
//             OPND_BYTES_W, FEED_EV_W
`include "mp_params.svh"
`include "op_params.svh"

module op_in_port (
    input logic clk,
    input logic rst_n,

    input logic                        start,
    input logic [      `MP_ADDR_W-1:0] base,
    input logic [`OP_OPND_BYTES_W-1:0] nbytes,
    input logic [`OP_OPND_BYTES_W-1:0] frame_bytes,

    output logic                  in_valid,
    input  logic                  in_ready,
    output logic [`MP_BEAT_W-1:0] in_data,
    output logic                  in_last,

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

    output logic [`OP_FEED_EV_W-1:0] ev,
    output logic [  `MP_BEATS_W-1:0] beats,
    output logic [    `MP_OCC_W-1:0] occupancy,
    output logic                     idle
);

  logic req_valid, req_ready, rsp_valid, rsp_ready, rsp_last;  // the feeder's read port
  logic [`MP_ADDR_W-1:0] req_addr;
  logic [`MP_TAG_W-1:0] req_tag, rsp_tag;
  logic [`MP_BEAT_W-1:0] rsp_data;

  op_feed u_feed (
      .clk,
      .rst_n,
      .start,
      .base,
      .nbytes,
      .frame_bytes,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats(beats),
      .req_tag,
      .rsp_valid,
      .rsp_ready,
      .rsp_data,
      .rsp_tag,
      .rsp_last,
      .in_valid,
      .in_ready,
      .in_data,
      .in_last,
      .idle,
      .ev
  );

  mp_rd_adapter u_adapter (
      .clk,
      .rst_n,
      .req_valid,
      .req_ready,
      .req_addr,
      .req_beats(beats),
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

endmodule : op_in_port
