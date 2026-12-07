// Module:     mc_queue
// Function:   The scheduler's window: a circular buffer of QUEUE_DEPTH requests in
//             arrival order, each with its decoded bank, row and column and its return-
//             buffer slot. An entry waits until its RD issues, then until its data has
//             arrived (done); the oldest done entry retires (the return buffer keeps it).
// Golden:     model/queue.py::queue_trace
// Latency:    1 cycle (an event in cycle t shows in the entry vectors from cycle t+1)
// Interfaces: in_valid/in_ready/in_bank/in_row/in_col/in_reuse/in_slot (allocation;
//             in_slot is the return-buffer slot, room says the buffer has one);
//             col_fire/col_idx, row_fire/row_idx (commands issued for an entry);
//             done_valid/done_slot (its data arrived) -> wait_vec, e_bank, e_row, e_col,
//             e_slot, head, after (entries at or after head), count, alloc, tail, retire,
//             col_first, row_first (levels)
// Parameters: QUEUE_DEPTH, QA_W, RA_W, BANK_W, ROW_W, COL_W
//
// Design follows Ramulator 2.1's request buffer (ReqBuffer, read_buffer_size 32). The
// queue and the return buffer allocate together in arrival order, so an entry's queue
// index is the low QA_W bits of its return slot: a data beat names its entry by its slot.
`include "mc_params.svh"

module mc_queue (
    input logic clk,
    input logic rst_n,

    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [`MC_BANK_W-1:0] in_bank,
    input  logic [ `MC_ROW_W-1:0] in_row,
    input  logic [ `MC_COL_W-1:0] in_col,
    input  logic                  in_reuse,
    input  logic [  `MC_RA_W-1:0] in_slot,
    input  logic                  room,

    input logic                col_fire,
    input logic [`MC_QA_W-1:0] col_idx,
    input logic                row_fire,
    input logic [`MC_QA_W-1:0] row_idx,
    input logic                done_valid,
    input logic [`MC_RA_W-1:0] done_slot,

    output logic [`MC_QUEUE_DEPTH-1:0]                 wait_vec,
    output logic [`MC_QUEUE_DEPTH-1:0][`MC_BANK_W-1:0] e_bank,
    output logic [`MC_QUEUE_DEPTH-1:0][ `MC_ROW_W-1:0] e_row,
    output logic [`MC_QUEUE_DEPTH-1:0][ `MC_COL_W-1:0] e_col,
    output logic [`MC_QUEUE_DEPTH-1:0][  `MC_RA_W-1:0] e_slot,
    output logic [       `MC_QA_W-1:0]                 head,
    output logic [`MC_QUEUE_DEPTH-1:0]                 after,
    output logic [         `MC_QA_W:0]                 count,
    output logic                                       alloc,
    output logic [       `MC_QA_W-1:0]                 tail,
    output logic                                       retire,
    output logic                                       col_first,
    output logic                                       row_first
);

  localparam int unsigned D = `MC_QUEUE_DEPTH;  // entries

  logic [D-1:0] wait_q, wait_d;  // allocated, RD not yet issued
  logic [D-1:0] done_q, done_d;  // data in the return buffer (or reused)
  logic [D-1:0] touched_q, touched_d;  // a command has been issued for it
  logic [D-1:0] after_q, after_d;  // index >= head: the age order the pickers need
  logic [D-1:0][`MC_BANK_W-1:0] bank_q, bank_d;
  logic [D-1:0][`MC_ROW_W-1:0] row_q, row_d;
  logic [D-1:0][`MC_COL_W-1:0] col_q, col_d;
  logic [D-1:0][`MC_RA_W-1:0] slot_q, slot_d;
  logic [`MC_QA_W-1:0] head_q, head_d, tail_q, tail_d, done_idx;
  logic [`MC_QA_W:0] count_q, count_d;

  assign in_ready = (count_q != (`MC_QA_W + 1)'(D)) && room;
  assign alloc    = in_valid && in_ready;
  assign retire   = (count_q != '0) && done_q[head_q];  // the oldest entry has its data
  assign done_idx = done_slot[`MC_QA_W-1:0];

  always_comb begin
    wait_d    = wait_q;
    done_d    = done_q;
    touched_d = touched_q;
    bank_d    = bank_q;
    row_d     = row_q;
    col_d     = col_q;
    slot_d    = slot_q;
    if (row_fire) touched_d[row_idx] = 1'b1;
    if (col_fire) begin
      wait_d[col_idx]    = 1'b0;
      touched_d[col_idx] = 1'b1;
    end
    if (done_valid) done_d[done_idx] = 1'b1;
    if (retire) done_d[head_q] = 1'b0;
    if (alloc) begin
      wait_d[tail_q]    = !in_reuse;
      done_d[tail_q]    = in_reuse;
      touched_d[tail_q] = 1'b0;
      bank_d[tail_q]    = in_bank;
      row_d[tail_q]     = in_row;
      col_d[tail_q]     = in_col;
      slot_d[tail_q]    = in_slot;
    end
    head_d  = retire ? head_q + `MC_QA_W'(1) : head_q;
    tail_d  = alloc ? tail_q + `MC_QA_W'(1) : tail_q;
    count_d = count_q + (`MC_QA_W + 1)'(alloc) - (`MC_QA_W + 1)'(retire);
    for (int e = 0; e < D; e++) after_d[e] = (`MC_QA_W'(e) >= head_d);
  end

  assign wait_vec  = wait_q;
  assign e_bank    = bank_q;
  assign e_row     = row_q;
  assign e_col     = col_q;
  assign e_slot    = slot_q;
  assign head      = head_q;
  assign after     = after_q;
  assign count     = count_q;
  assign tail      = tail_q;
  assign col_first = !touched_q[col_idx];
  assign row_first = !touched_q[row_idx];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      wait_q    <= '0;
      done_q    <= '0;
      touched_q <= '0;
      after_q   <= '1;
      head_q    <= '0;
      tail_q    <= '0;
      count_q   <= '0;
    end else begin
      wait_q    <= wait_d;
      done_q    <= done_d;
      touched_q <= touched_d;
      after_q   <= after_d;
      head_q    <= head_d;
      tail_q    <= tail_d;
      count_q   <= count_d;
    end
  end

  // Entry payload: read only while the entry is allocated, so it needs no reset.
  always_ff @(posedge clk) begin
    bank_q <= bank_d;
    row_q  <= row_d;
    col_q  <= col_d;
    slot_q <= slot_d;
  end

  // done_slot's bits above QA_W name the return slot, not the entry.
  logic unused;
  assign unused = &{1'b0, done_slot};

endmodule : mc_queue
