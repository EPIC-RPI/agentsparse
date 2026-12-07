// Module:     op_seq_shadow
// Function:   The sequencer's register shadow: per configuration word (its op_seq_walk
//             index) the last value given to the shell or queued for it, with its
//             register offset; a valid bit (the word holds a value in this run) and a
//             dirty bit (queued, not yet written). The compare sets words, the issue
//             takes the dirty words lowest index first.
// Golden:     model/seq.py::Shadow
// Latency:    the stored word one cycle after its index is addressed (the compare's
//             index while it runs, else the first dirty word's); bits 1 cycle
// Interfaces: control [pulse]: clear (nothing valid, nothing dirty), forget (nothing
//               valid);
//             set [valid-only]: set_en, set_idx, set_off, set_val (stored, valid, dirty);
//             read [memory]: cmp_busy, cmp_idx -> rd_off, rd_val (one cycle later: the
//               compare's index while cmp_busy, else the first dirty word's);
//             held [level]: cmp_held (the word at cmp_idx holds a value, same cycle);
//             queue [level]: pending (a word is dirty);
//             written [pulse]: taken (the first dirty word was written)
// Testbench:  tb/op_seq
// Parameters: AXIL_ADDR_W (module parameters N_SH, SH_AW, WORD)
`include "mp_params.svh"

module op_seq_shadow #(
    parameter int unsigned N_SH  = 19,            // configuration words
    parameter int unsigned SH_AW = $clog2(N_SH),  // index bits
    parameter int unsigned WORD  = 32             // register word bits (fixed)
) (
    input logic clk,
    input logic rst_n,

    input logic clear,
    input logic forget,

    input logic                       set_en,
    input logic [          SH_AW-1:0] set_idx,
    input logic [`MP_AXIL_ADDR_W-1:0] set_off,
    input logic [           WORD-1:0] set_val,

    input  logic             cmp_busy,
    input  logic [SH_AW-1:0] cmp_idx,
    output logic             cmp_held,

    output logic                       pending,
    input  logic                       taken,
    output logic [`MP_AXIL_ADDR_W-1:0] rd_off,
    output logic [           WORD-1:0] rd_val
);

  localparam int unsigned AW = `MP_AXIL_ADDR_W;  // register offset bits
  localparam int unsigned CNT_W = (N_SH > 1) ? $clog2(N_SH) : 1;  // index bits of the scan

  logic [N_SH-1:0] valid_q, valid_d, dirty_q, dirty_d;
  logic [CNT_W-1:0] first;
  logic none;
  logic [SH_AW-1:0] rd_addr;
  logic [AW+WORD-1:0] rd_data;

  lzc #(  // the lowest dirty index: trailing zeros of the dirty bits (common_cells)
      .WIDTH(N_SH),
      .MODE (1'b0)
  ) u_first (
      .in_i   (dirty_q),
      .cnt_o  (first),
      .empty_o(none)
  );

  assign rd_addr = cmp_busy ? cmp_idx : SH_AW'(first);
  assign cmp_held = valid_q[cmp_idx];
  assign pending = !none;
  assign {rd_off, rd_val} = rd_data;

  asp_ram_sdp #(
      .AW(SH_AW),
      .DW(AW + WORD)
  ) u_words (
      .clk,
      .wr_en  (set_en),
      .wr_addr(set_idx),
      .wr_data({set_off, set_val}),
      .rd_addr,
      .rd_data
  );

  always_comb begin
    valid_d = valid_q;
    dirty_d = dirty_q;
    if (taken) dirty_d[first] = 1'b0;
    if (set_en) {valid_d[set_idx], dirty_d[set_idx]} = 2'b11;
    if (forget) valid_d = '0;
    if (clear) {valid_d, dirty_d} = '0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid_q <= '0;
      dirty_q <= '0;
    end else begin
      valid_q <= valid_d;
      dirty_q <= dirty_d;
    end
  end

endmodule : op_seq_shadow
