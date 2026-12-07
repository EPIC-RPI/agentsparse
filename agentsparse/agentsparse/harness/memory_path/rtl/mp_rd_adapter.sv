// Module:     mp_rd_adapter
// Function:   Adapts the unit's request/response interface to an AXI4 read master: one
//             INCR burst per request (ARID = tag), at most MAX_OUTSTANDING bursts in
//             flight, read beats buffered in a FIFO on their way back as responses.
// Golden:     model/adapter.py::ar_stream
// Latency:    request accepted -> ARVALID 1 cycle (registered); RVALID -> rsp_valid 1 cycle
//             (through the response FIFO)
// Interfaces: req [stream]: req_* (requests in);
//             rsp [stream]: rsp_* (responses out);
//             AXI AR [stream]: m_ar* (read address);
//             AXI R [stream]: m_r* (read data);
//             occupancy [level]: occupancy (bursts accepted by the memory whose last beat has
//               not returned)
// Parameters: BEAT_W, BEAT_BYTES, BEATS_W, TAG_W, ADDR_W, MAX_OUTSTANDING, OCC_W,
//             RSP_FIFO_DEPTH, AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W
`include "mp_params.svh"

module mp_rd_adapter (
    input logic clk,
    input logic rst_n,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MP_ADDR_W-1:0] req_addr,
    input  logic [`MP_BEATS_W-1:0] req_beats,
    input  logic [  `MP_TAG_W-1:0] req_tag,

    output logic                  rsp_valid,
    input  logic                  rsp_ready,
    output logic [`MP_BEAT_W-1:0] rsp_data,
    output logic [ `MP_TAG_W-1:0] rsp_tag,
    output logic                  rsp_last,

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

    output logic [`MP_OCC_W-1:0] occupancy
);

  localparam int unsigned RSP_W = `MP_BEAT_W + `MP_TAG_W + 1;  // {data, tag, last}
  localparam logic [`MP_AXI_BURST_W-1:0] BURST_INCR = 1;  // AXI burst type INCR
  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam logic [`MP_AXI_SIZE_W-1:0] SIZE = `MP_AXI_SIZE_W'(BB_BITS);  // AXI size: a beat

  logic arvalid_q, arvalid_d;
  logic [`MP_ADDR_W-1:0] araddr_q, araddr_d;
  logic [`MP_AXI_LEN_W-1:0] arlen_q, arlen_d;
  logic [`MP_TAG_W-1:0] arid_q, arid_d;
  logic [`MP_OCC_W-1:0] credits_q, credits_d;  // issued into the AR register, not retired
  logic [`MP_OCC_W-1:0] occ_q, occ_d;  // accepted by the memory, not retired
  logic issue, ar_fire, retire, push_ready;

  assign req_ready = (!arvalid_q || m_arready) && (credits_q != `MP_OCC_W'(`MP_MAX_OUTSTANDING));
  assign issue     = req_valid && req_ready;
  assign ar_fire   = arvalid_q && m_arready;
  assign retire    = m_rvalid && m_rready && m_rlast;

  always_comb begin
    arvalid_d = arvalid_q;
    araddr_d  = araddr_q;
    arlen_d   = arlen_q;
    arid_d    = arid_q;
    if (ar_fire) arvalid_d = 1'b0;
    if (issue) begin
      arvalid_d = 1'b1;
      araddr_d  = req_addr;
      arlen_d   = `MP_AXI_LEN_W'(req_beats) - `MP_AXI_LEN_W'(1);
      arid_d    = req_tag;
    end
    credits_d = credits_q + `MP_OCC_W'(issue) - `MP_OCC_W'(retire);
    occ_d     = occ_q + `MP_OCC_W'(ar_fire) - `MP_OCC_W'(retire);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      arvalid_q <= 1'b0;
      araddr_q  <= '0;
      arlen_q   <= '0;
      arid_q    <= '0;
      credits_q <= '0;
      occ_q     <= '0;
    end else begin
      arvalid_q <= arvalid_d;
      araddr_q  <= araddr_d;
      arlen_q   <= arlen_d;
      arid_q    <= arid_d;
      credits_q <= credits_d;
      occ_q     <= occ_d;
    end
  end

  assign m_arvalid = arvalid_q;
  assign m_araddr  = araddr_q;
  assign m_arlen   = arlen_q;
  assign m_arid    = arid_q;
  assign m_arsize  = SIZE;
  assign m_arburst = BURST_INCR;
  assign occupancy = occ_q;

  // Read data: AXI R -> FIFO -> rsp. RREADY is the FIFO's room, never the unit's ready.
  assign m_rready  = push_ready;

  logic [$clog2(`MP_RSP_FIFO_DEPTH+1)-1:0] rsp_count;
  asp_fifo #(
      .WIDTH(RSP_W),
      .DEPTH(`MP_RSP_FIFO_DEPTH)
  ) u_rsp_fifo (
      .clk,
      .rst_n,
      .push_valid(m_rvalid),
      .push_ready(push_ready),
      .push_data ({m_rdata, m_rid, m_rlast}),
      .pop_valid (rsp_valid),
      .pop_ready (rsp_ready),
      .pop_data  ({rsp_data, rsp_tag, rsp_last}),
      .count     (rsp_count)
  );

  logic unused;
  assign unused = &{1'b0, rsp_count};

endmodule : mp_rd_adapter
