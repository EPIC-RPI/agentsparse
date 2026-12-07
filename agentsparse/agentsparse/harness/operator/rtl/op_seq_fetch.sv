// Module:     op_seq_fetch
// Function:   Reads one record, its eight words, from the program store into the record
//             register the rest of the sequencer reads.
// Golden:     model/seq.py::decode
// Latency:    9 cycles from go to done (one word per cycle, the store's read one cycle
//             late)
// Interfaces: control [pulse]: go; record index [static]: rec_idx;
//             store read [memory]: rd_addr -> rd_data (one cycle later);
//             record [level]: rec; result [pulse]: done
// Testbench:  tb/op_seq
// Parameters: none (module parameters REC_AW, STORE_AW, WORD, REC_WORDS)

module op_seq_fetch #(
    parameter int unsigned REC_AW    = 9,   // log2 records in the program store
    parameter int unsigned STORE_AW  = 13,  // program store word-address bits
    parameter int unsigned WORD      = 32,  // record word bits (fixed)
    parameter int unsigned REC_WORDS = 8    // words per record (fixed, model/seq.py)
) (
    input logic clk,
    input logic rst_n,

    input  logic                      go,
    input  logic [        REC_AW-1:0] rec_idx,
    output logic [      STORE_AW-1:0] rd_addr,
    input  logic [          WORD-1:0] rd_data,
    output logic [REC_WORDS*WORD-1:0] rec,
    output logic                      done
);

  localparam int unsigned F_W = $clog2(REC_WORDS) + 1;  // 0..REC_WORDS: word issued

  logic [F_W-1:0] f_q, f_d;
  logic busy_q, busy_d, done_q, done_d;
  logic [REC_WORDS-1:0][WORD-1:0] rec_q, rec_d;

  assign rd_addr = STORE_AW'({rec_idx, f_q[F_W-2:0]});
  assign rec     = rec_q;
  assign done    = done_q;

  always_comb begin
    f_d    = f_q;
    busy_d = busy_q;
    done_d = 1'b0;
    rec_d  = rec_q;
    if (go) {f_d, busy_d} = {F_W'(1), 1'b1};  // word 0 was addressed while idle
    else if (busy_q) begin  // the word issued last cycle arrives now
      rec_d[f_q[F_W-2:0]-1'b1] = rd_data;
      f_d = f_q + F_W'(1);
      if (f_q == F_W'(REC_WORDS)) {busy_d, done_d, f_d} = {2'b01, F_W'(0)};  // idle at 0
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      f_q    <= '0;
      busy_q <= 1'b0;
      done_q <= 1'b0;
    end else begin
      f_q    <= f_d;
      busy_q <= busy_d;
      done_q <= done_d;
    end
  end

  always_ff @(posedge clk) begin
    rec_q <= rec_d;  // data: read only after done
  end

endmodule : op_seq_fetch
