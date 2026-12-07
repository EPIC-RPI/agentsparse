// Module:     mc_return
// Function:   The return buffer: RETURN_DEPTH beats in arrival order, separate from the
//             scheduler's window. A slot is taken when its request enters the queue, its
//             beat is written when the DRAM returns it, and slots go to the user strictly
//             in arrival order once retired by the queue (a reused slot repeats the beat
//             returned before it).
// Golden:     model/rdpath.py::return_stream
// Latency:    3 cycles from a retire to rsp_valid when the buffer is otherwise empty
//             (count, buffer read, output FIFO); one beat per cycle while the user takes them
// Interfaces: alloc/alloc_tag/alloc_last/alloc_reuse -> tail, room (a slot is free);
//             wr_valid/wr_slot/wr_data (beats from the read slot, no back-pressure);
//             retire (the oldest queue entry has its data); rsp_valid/rsp_ready/rsp_data/
//             rsp_tag/rsp_last (user responses)
// Parameters: RET_DEPTH, RA_W, BEAT_W, TAG_W, RET_FIFO_DEPTH
//
// Design follows the in-order return of the U280 port ("in the order of arrival",
// PG276) and LiteDRAM's native port. Decoupling it from the queue means a slow user
// fills this buffer, not the scheduler's window.
`include "mc_params.svh"

module mc_return (
    input logic clk,
    input logic rst_n,

    input  logic                 alloc,
    input  logic [`MC_TAG_W-1:0] alloc_tag,
    input  logic                 alloc_last,
    input  logic                 alloc_reuse,
    output logic [ `MC_RA_W-1:0] tail,
    output logic                 room,

    input logic                  wr_valid,
    input logic [  `MC_RA_W-1:0] wr_slot,
    input logic [`MC_BEAT_W-1:0] wr_data,
    input logic                  retire,

    output logic                  rsp_valid,
    input  logic                  rsp_ready,
    output logic [`MC_BEAT_W-1:0] rsp_data,
    output logic [ `MC_TAG_W-1:0] rsp_tag,
    output logic                  rsp_last
);

  localparam int unsigned MW = `MC_TAG_W + 2;  // per-slot meta: {reuse, last, tag}
  localparam int unsigned FW = `MC_BEAT_W + `MC_TAG_W + 1;  // output FIFO word
  localparam int unsigned CW = $clog2(`MC_RET_FIFO_DEPTH + 1);  // its count bits

  logic [`MC_RA_W-1:0] head_q, head_d, tail_q, tail_d;
  logic [`MC_RA_W:0] used_q, used_d, ready_q, ready_d;  // slots taken; retired, not read
  logic [`MC_BEAT_W-1:0] ram_data, beat, prev_q, prev_d;
  logic [MW-1:0] meta;
  logic go, rd_q, push_ready;
  logic [CW-1:0] fifo_count;

  asp_ram_sdp #(
      .AW(`MC_RA_W),
      .DW(`MC_BEAT_W)
  ) u_data (
      .clk,
      .wr_en  (wr_valid),
      .wr_addr(wr_slot),
      .wr_data(wr_data),
      .rd_addr(head_q),
      .rd_data(ram_data)
  );
  asp_ram_sdp #(
      .AW(`MC_RA_W),
      .DW(MW)
  ) u_meta (
      .clk,
      .wr_en  (alloc),
      .wr_addr(tail_q),
      .wr_data({alloc_reuse, alloc_last, alloc_tag}),
      .rd_addr(head_q),
      .rd_data(meta)
  );

  // Read the oldest retired slot when the FIFO keeps room for every read in flight.
  assign go     = (ready_q != '0) && (CW'(fifo_count) + CW'(rd_q) < CW'(`MC_RET_FIFO_DEPTH));
  assign beat   = meta[MW-1] ? prev_q : ram_data;
  assign prev_d = rd_q ? beat : prev_q;
  assign tail   = tail_q;
  assign room   = (used_q != (`MC_RA_W + 1)'(`MC_RET_DEPTH));

  always_comb begin
    head_d  = go ? head_q + `MC_RA_W'(1) : head_q;
    tail_d  = alloc ? tail_q + `MC_RA_W'(1) : tail_q;
    used_d  = used_q + (`MC_RA_W + 1)'(alloc) - (`MC_RA_W + 1)'(go);
    ready_d = ready_q + (`MC_RA_W + 1)'(retire) - (`MC_RA_W + 1)'(go);
  end

  asp_fifo #(
      .WIDTH(FW),
      .DEPTH(`MC_RET_FIFO_DEPTH)
  ) u_out (
      .clk,
      .rst_n,
      .push_valid(rd_q),
      .push_ready,
      .push_data({meta[`MC_TAG_W:0], beat}),
      .pop_valid(rsp_valid),
      .pop_ready(rsp_ready),
      .pop_data({rsp_last, rsp_tag, rsp_data}),
      .count(fifo_count)
  );

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      head_q  <= '0;
      tail_q  <= '0;
      used_q  <= '0;
      ready_q <= '0;
      rd_q    <= 1'b0;
    end else begin
      head_q  <= head_d;
      tail_q  <= tail_d;
      used_q  <= used_d;
      ready_q <= ready_d;
      rd_q    <= go;
    end
  end

  // The last beat returned (for reuse): read only after a first read, so no reset.
  always_ff @(posedge clk) begin
    prev_q <= prev_d;
  end

  // The FIFO cannot overflow: go leaves room for every read in flight.
  logic unused;
  assign unused = &{1'b0, push_ready};

endmodule : mc_return
