// Module:     mc_split
// Function:   The controller's front end: turns each user read request (address, beats,
//             tag) into one transaction per beat, in order, marking the request's last.
// Golden:     model/split.py::split
// Latency:    first transaction offered 1 cycle after the request is accepted; one
//             transaction per cycle; the next request is accepted with the last one
// Interfaces: req_valid/req_ready/req_addr/req_beats/req_tag (memory-path request
//             stream in); tx_valid/tx_ready/tx_addr/tx_tag/tx_last (transactions out)
// Parameters: ADDR_W, BEATS_W, TAG_W, TX_AW, BB_BITS, DEV_AW, PAGE_BYTES, BEAT_BYTES
//
// Design follows every controller front end the profile lists (an AXI burst becomes
// fixed-size DRAM transactions, 32 B on HBM, 64 B on DDR5; Ramulator 2.1 rejects larger
// requests, generic_dram_system.cpp:55-59). Address bits above the channel are ignored.
// A request never crosses a page (the memory-path rule), so only the in-page bits count.
`include "mc_params.svh"

module mc_split (
    input logic clk,
    input logic rst_n,

    input  logic                   req_valid,
    output logic                   req_ready,
    input  logic [ `MC_ADDR_W-1:0] req_addr,
    input  logic [`MC_BEATS_W-1:0] req_beats,
    input  logic [  `MC_TAG_W-1:0] req_tag,

    output logic                 tx_valid,
    input  logic                 tx_ready,
    output logic [`MC_TX_AW-1:0] tx_addr,
    output logic [`MC_TAG_W-1:0] tx_tag,
    output logic                 tx_last
);

  localparam int unsigned PG = $clog2(`MC_PAGE_BYTES / `MC_BEAT_BYTES);  // in-page bits

  logic [`MC_TX_AW-1:0] addr_q, addr_d;  // next transaction's address
  logic [`MC_BEATS_W-1:0] left_q, left_d;  // transactions of the request still to send
  logic [`MC_TAG_W-1:0] tag_q, tag_d;
  logic req_fire, tx_fire;

  assign tx_valid  = (left_q != '0);
  assign tx_last   = (left_q == `MC_BEATS_W'(1));
  assign tx_addr   = addr_q;
  assign tx_tag    = tag_q;
  assign tx_fire   = tx_valid && tx_ready;
  assign req_ready = (left_q == '0) || (tx_last && tx_ready);
  assign req_fire  = req_valid && req_ready;

  always_comb begin
    addr_d = addr_q;
    left_d = left_q;
    tag_d  = tag_q;
    if (tx_fire) begin
      addr_d = {addr_q[`MC_TX_AW-1:PG], addr_q[PG-1:0] + PG'(1)};  // never leaves its page
      left_d = left_q - `MC_BEATS_W'(1);
    end
    if (req_fire) begin
      addr_d = req_addr[`MC_BB_BITS+:`MC_TX_AW];
      left_d = req_beats;
      tag_d  = req_tag;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      addr_q <= '0;
      left_q <= '0;
      tag_q  <= '0;
    end else begin
      addr_q <= addr_d;
      left_q <= left_d;
      tag_q  <= tag_d;
    end
  end

  // Bits outside the channel (above DEV_AW) and inside a transaction (below BB_BITS).
  logic unused;
  assign unused = &{1'b0, req_addr[`MC_ADDR_W-1:`MC_DEV_AW], req_addr[`MC_BB_BITS-1:0]};

endmodule : mc_split
