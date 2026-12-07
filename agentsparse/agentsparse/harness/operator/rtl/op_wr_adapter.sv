// Module:     op_wr_adapter
// Function:   A unit's write port to an AXI4 write master (KV append into resident memory):
//             a burst request (address, 1..MAX_BURST beats, never across a 4 KiB page:
//             the unit's rule, as on its read port) becomes one INCR burst (AWID 0), its
//             data beats follow in order once their burst's address has been accepted,
//             each with its byte enables (wr_dstrb: byte i of the beat is written when bit
//             i is set; a unit without the port has it tied to all ones), and wr_pending
//             counts the bursts requested and not yet acknowledged (B), so a unit can wait
//             for its writes before it reads them back. At most `OP_WR_MAX_PEND bursts
//             are pending; a request waits while that many are.
// Golden:     model/wr_port.py::write_bursts
// Latency:    request -> AWVALID 1 cycle (registered); a data beat passes in the cycle it
//             is offered once its burst's AW was taken; B -> wr_pending - 1 next cycle
// Interfaces: wr [stream]: wr_valid, wr_ready, wr_addr, wr_beats (burst requests);
//             wd [stream]: wr_dvalid, wr_dready, wr_data, wr_dstrb, wr_dlast (their beats);
//             wr_pending [level]: bursts requested, not yet acknowledged;
//             AXI AW [stream]: m_aw*; AXI W [stream]: m_w*; AXI B [stream]: m_bvalid, m_bready
// Parameters: ADDR_W, BEAT_W, BEAT_BYTES, BEATS_W, AXI_LEN_W, AXI_SIZE_W, AXI_BURST_W,
//             WR_PEND_W, WR_MAX_PEND
`include "mp_params.svh"
`include "op_wr_params.svh"

module op_wr_adapter (
    input logic clk,
    input logic rst_n,

    input  logic                      wr_valid,
    output logic                      wr_ready,
    input  logic [    `MP_ADDR_W-1:0] wr_addr,
    input  logic [   `MP_BEATS_W-1:0] wr_beats,
    input  logic                      wr_dvalid,
    output logic                      wr_dready,
    input  logic [    `MP_BEAT_W-1:0] wr_data,
    input  logic [`MP_BEAT_BYTES-1:0] wr_dstrb,
    input  logic                      wr_dlast,
    output logic [ `OP_WR_PEND_W-1:0] wr_pending,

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

  localparam int unsigned MAX_PEND = `OP_WR_MAX_PEND;  // fits `OP_WR_PEND_W bits
  localparam int unsigned PEND_W = `OP_WR_PEND_W;

  logic aw_q, aw_d, req_fire, aw_fire, w_end, b_fire, w_open;
  logic [`MP_ADDR_W-1:0] addr_q, addr_d;
  logic [`MP_AXI_LEN_W-1:0] len_q, len_d;
  logic [PEND_W-1:0] pend_q, pend_d, wcred_q, wcred_d;  // pending bursts; AWs taken, W not done

  assign req_fire   = wr_valid && wr_ready;
  assign aw_fire    = m_awvalid && m_awready;
  assign w_end      = m_wvalid && m_wready && m_wlast;
  assign b_fire     = m_bvalid && m_bready;
  assign w_open     = wcred_q != '0;  // the front burst's address was accepted
  assign wr_ready   = (!aw_q || m_awready) && (int'(pend_q) < MAX_PEND);
  assign m_awvalid  = aw_q;
  assign m_awaddr   = addr_q;
  assign m_awlen    = len_q;
  assign m_awsize   = `MP_AXI_SIZE_W'($clog2(`MP_BEAT_BYTES));
  assign m_awburst  = `MP_AXI_BURST_W'(1);  // INCR
  assign m_wvalid   = wr_dvalid && w_open;
  assign wr_dready  = m_wready && w_open;
  assign m_wdata    = wr_data;
  assign m_wstrb    = wr_dstrb;
  assign m_wlast    = wr_dlast;
  assign m_bready   = 1'b1;
  assign wr_pending = pend_q;

  always_comb begin
    aw_d    = req_fire || (aw_q && !m_awready);
    addr_d  = req_fire ? wr_addr : addr_q;
    len_d   = req_fire ? `MP_AXI_LEN_W'(wr_beats - 1'b1) : len_q;
    pend_d  = pend_q + PEND_W'(req_fire) - PEND_W'(b_fire);
    wcred_d = wcred_q + PEND_W'(aw_fire) - PEND_W'(w_end);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      aw_q    <= 1'b0;
      addr_q  <= '0;
      len_q   <= '0;
      pend_q  <= '0;
      wcred_q <= '0;
    end else begin
      aw_q    <= aw_d;
      addr_q  <= addr_d;
      len_q   <= len_d;
      pend_q  <= pend_d;
      wcred_q <= wcred_d;
    end
  end

endmodule : op_wr_adapter
