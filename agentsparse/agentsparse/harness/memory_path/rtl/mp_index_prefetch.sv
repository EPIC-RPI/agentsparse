// Module:     mp_index_prefetch
// Function:   The index-gather front end: reads the index list from the side table in
//             order and turns each index into (page-start flag, block byte address,
//             index), queued in a small FIFO for the request assembler.
// Golden:     model/index_gather.py::prefetch
// Golden-timing: model/index_gather.py::prefetch_head_cycles
// Latency:    4 cycles from a table read to the entry at the FIFO head (table read,
//             capture, offset and low address half, high address half into the FIFO)
// Interfaces: start [pulse]: start (restart at list position 0);
//             config [static]: cfg_base, cfg_len, log2b (stable from start to done);
//             side table [memory]: tbl_addr -> tbl_data (one cycle later);
//             entries [stream]: ent_valid, ent_ready, ent_pstart, ent_addr, ent_idx (entries
//               out)
// Parameters: BEAT_BYTES, ADDR_W, LEN_W, TBL_AW, TBL_DW, PAGE_BEATS, LOG2B_W
`include "mp_params.svh"

module mp_index_prefetch (
    input logic clk,
    input logic rst_n,

    input logic                   start,
    input logic [ `MP_ADDR_W-1:0] cfg_base,
    input logic [  `MP_LEN_W-1:0] cfg_len,
    input logic [`MP_LOG2B_W-1:0] log2b,

    output logic [`MP_TBL_AW-1:0] tbl_addr,
    input  logic [`MP_TBL_DW-1:0] tbl_data,

    output logic                  ent_valid,
    input  logic                  ent_ready,
    output logic                  ent_pstart,
    output logic [`MP_ADDR_W-1:0] ent_addr,
    output logic [`MP_TBL_DW-1:0] ent_idx
);

  localparam int unsigned BB_BITS = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam int unsigned PAGE_BITS = $clog2(`MP_PAGE_BEATS);  // beat-in-page address bits
  localparam int unsigned DEPTH = 8;  // FIFO entries: more than the 4 words in flight
  localparam int unsigned CNT_W = $clog2(DEPTH + 1);  // FIFO occupancy bits
  localparam int unsigned ENT_W = 1 + `MP_ADDR_W + `MP_TBL_DW;  // {page start, addr, index}
  localparam int unsigned LO_W = `MP_ADDR_W / 2;  // address bits added in the first cycle
  localparam int unsigned HI_W = `MP_ADDR_W - LO_W;  // and in the second

  logic active_q, active_d;  // list positions are left to read
  logic [`MP_LEN_W-1:0] rd_k_q, rd_k_d;  // next list position to read
  logic pend_q, pend_d;  // a table read was issued last cycle
  logic ent_v_q, ent_v_d;  // ent_q holds a table word
  logic [`MP_TBL_DW-1:0] ent_q, ent_d;  // the captured table word
  logic lo_v_q, lo_v_d;  // the stage below holds an entry
  logic [LO_W:0] lo_q, lo_d;  // low half of cfg_base + offset, with its carry out
  logic [HI_W-1:0] off_hi_q, off_hi_d;  // high half of the offset
  logic pstart_q, pstart_d;  // the block begins a page
  logic [`MP_TBL_DW-1:0] idx_q, idx_d;  // the index
  logic [`MP_ADDR_W-1:0] beat;  // the block's first beat, relative to cfg_base
  logic [`MP_ADDR_W-1:0] off;  // the block's byte offset from cfg_base
  logic [`MP_ADDR_W-1:0] addr;  // the block's byte address
  logic [CNT_W-1:0] count, in_flight;
  logic issue, push_ready;

  // Read the table while the FIFO has room for every word already on its way.
  assign in_flight = count + CNT_W'(pend_q) + CNT_W'(ent_v_q) + CNT_W'(lo_v_q);
  assign issue = active_q && (in_flight < CNT_W'(DEPTH));
  assign tbl_addr = rd_k_q[`MP_TBL_AW-1:0];

  // The 64-bit address add is split over two cycles (a carry chain that long misses
  // 300 MHz on ASAP7): the low half beside the shift, the high half with its carry next.
  assign beat = `MP_ADDR_W'(ent_q) << log2b;
  assign off = beat << BB_BITS;
  assign addr = {cfg_base[`MP_ADDR_W-1:LO_W] + off_hi_q + HI_W'(lo_q[LO_W]), lo_q[LO_W-1:0]};

  always_comb begin
    rd_k_d   = issue ? rd_k_q + `MP_LEN_W'(1) : rd_k_q;
    active_d = active_q && !(issue && rd_k_d == cfg_len);
    if (start) begin
      rd_k_d   = '0;
      active_d = (cfg_len != '0);
    end
    pend_d = issue;
    ent_v_d = pend_q;
    ent_d = tbl_data;
    lo_v_d = ent_v_q;
    lo_d = {1'b0, cfg_base[LO_W-1:0]} + {1'b0, off[LO_W-1:0]};
    off_hi_d = off[`MP_ADDR_W-1:LO_W];
    pstart_d = (beat[PAGE_BITS-1:0] == '0);
    idx_d = ent_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active_q <= 1'b0;
      rd_k_q <= '0;
      pend_q <= 1'b0;
      ent_v_q <= 1'b0;
      ent_q <= '0;
      lo_v_q <= 1'b0;
      lo_q <= '0;
      off_hi_q <= '0;
      pstart_q <= 1'b0;
      idx_q <= '0;
    end else begin
      active_q <= active_d;
      rd_k_q <= rd_k_d;
      pend_q <= pend_d;
      ent_v_q <= ent_v_d;
      ent_q <= ent_d;
      lo_v_q <= lo_v_d;
      lo_q <= lo_d;
      off_hi_q <= off_hi_d;
      pstart_q <= pstart_d;
      idx_q <= idx_d;
    end
  end

  asp_fifo #(
      .WIDTH(ENT_W),
      .DEPTH(DEPTH)
  ) u_fifo (
      .clk,
      .rst_n,
      .push_valid(lo_v_q),
      .push_ready(push_ready),
      .push_data ({pstart_q, addr, idx_q}),
      .pop_valid (ent_valid),
      .pop_ready (ent_ready),
      .pop_data  ({ent_pstart, ent_addr, ent_idx}),
      .count     (count)
  );

  // push_ready is not needed: the issue rule keeps room for every word in flight.
  logic unused;
  assign unused = &{1'b0, push_ready};

endmodule : mp_index_prefetch
