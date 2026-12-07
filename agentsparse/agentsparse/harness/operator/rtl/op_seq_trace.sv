// Module:     op_seq_trace
// Function:   The sequencer's per-call record: counts cycles from a program's start,
//             stamps the cycle each START was answered and the cycle each call was seen
//             finished, waits for the call's configuration hash (none on an error, none
//             once an abort is pending) and writes one 4-word entry per call into the
//             trace memory (wrapping).
// Golden:     model/seq.py::trace_entry
// Latency:    the entry is written 1 cycle after the call's hash is counted (1 cycle
//             after done_valid on an error); written 1 cycle after that
// Interfaces: control [pulse]: run_start, mark_start; running [level]: running;
//             abort [level]: give_up (an abort is pending: write without the hash);
//             unit [static]: start_unit (the record's unit, taken at mark_start);
//             call [valid-only]: done_valid, done_call, done_err;
//             hashes [level]: hash, hash_count;
//             trace write [memory]: wr_en, wr_addr, wr_data;
//             result [pulse]: written; counts [level]: count, cycles
// Testbench:  tb/op_seq
// Parameters: none (module parameters TRACE_AW, ERR_W, WORD, CYC_W, UNIT_W, ENTRY_W)

module op_seq_trace #(
    parameter int unsigned TRACE_AW = 9,   // log2 trace entries
    parameter int unsigned ERR_W    = 4,   // halt code bits
    parameter int unsigned WORD     = 32,  // trace word bits (fixed)
    parameter int unsigned CYC_W    = 64,  // cycle counter bits (CYCLES register pair)
    parameter int unsigned UNIT_W   = 4,   // unit index bits
    parameter int unsigned ENTRY_W  = 128  // a trace entry: four words (fixed)
) (
    input logic clk,
    input logic rst_n,

    input logic run_start,
    input logic running,
    input logic mark_start,
    input logic [UNIT_W-1:0] start_unit,
    input logic give_up,

    input logic             done_valid,
    input logic [ WORD-1:0] done_call,
    input logic [ERR_W-1:0] done_err,

    input logic [WORD-1:0] hash,
    input logic [WORD-1:0] hash_count,

    output logic                wr_en,
    output logic [TRACE_AW-1:0] wr_addr,
    output logic [ ENTRY_W-1:0] wr_data,
    output logic                written,
    output logic [    WORD-1:0] count,
    output logic [   CYC_W-1:0] cycles
);

  localparam int unsigned CALL_W = 16;  // call index field of an entry (word 0 [15:0])
  localparam int unsigned ERR_LSB = 24;  // error code field (word 0 [27:24])

  logic [CYC_W-1:0] cycles_q, cycles_d;
  logic [WORD-1:0] t_start_q, t_start_d, t_done_q, t_done_d, count_q, count_d;
  logic [WORD-1:0] base_q, base_d, word0_q, word0_d;
  logic [UNIT_W-1:0] unit_q, unit_d;  // the call's unit, from its START
  logic wait_q, wait_d, written_q, written_d, hashed, err_q, err_d;

  assign hashed  = hash_count - base_q > count_q;  // this call's START has its hash
  assign wr_en   = wait_q && (hashed || err_q || give_up);
  assign wr_addr = count_q[TRACE_AW-1:0];
  assign wr_data = {hash, t_done_q, t_start_q, word0_q};
  assign written = written_q;
  assign count   = count_q;
  assign cycles  = cycles_q;

  always_comb begin
    cycles_d  = running ? cycles_q + CYC_W'(1) : cycles_q;
    t_start_d = mark_start ? cycles_q[WORD-1:0] : t_start_q;
    unit_d    = mark_start ? start_unit : unit_q;
    t_done_d  = t_done_q;
    word0_d   = word0_q;
    err_d     = err_q;
    wait_d    = wait_q && !wr_en;
    written_d = wr_en;
    count_d   = count_q + WORD'(wr_en);
    base_d    = base_q;
    if (done_valid) begin
      t_done_d = cycles_q[WORD-1:0];
      word0_d = WORD'(done_call[CALL_W-1:0]) | (WORD'(unit_q) << CALL_W)
          | (WORD'(done_err) << ERR_LSB);
      err_d = done_err != '0;
      wait_d = 1'b1;
    end
    if (run_start) begin
      cycles_d = '0;
      count_d  = '0;
      base_d   = hash_count;
      wait_d   = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cycles_q  <= '0;
      t_start_q <= '0;
      unit_q    <= '0;
      t_done_q  <= '0;
      word0_q   <= '0;
      err_q     <= 1'b0;
      wait_q    <= 1'b0;
      written_q <= 1'b0;
      count_q   <= '0;
      base_q    <= '0;
    end else begin
      cycles_q  <= cycles_d;
      t_start_q <= t_start_d;
      unit_q    <= unit_d;
      t_done_q  <= t_done_d;
      word0_q   <= word0_d;
      err_q     <= err_d;
      wait_q    <= wait_d;
      written_q <= written_d;
      count_q   <= count_d;
      base_q    <= base_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, done_call[WORD-1:CALL_W]};

endmodule : op_seq_trace
