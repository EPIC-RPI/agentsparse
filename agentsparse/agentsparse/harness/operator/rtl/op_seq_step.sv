// Module:     op_seq_step
// Function:   The sequencer's program counter: has each record fetched (or takes the one
//             op_seq_ahead prepared while the previous call ran), has a CALL compared
//             into the register shadow and its words issued, hands its wait to the waiter
//             and traces it; issues a WRITE; executes LOOP (next token, jump to ENTRY
//             while t < N_TOKENS) and HALT; halts with a code on the first failed check
//             (a WRITE the issue refused, ERR_PROT: with the PC at that record).
// Golden:     model/seq.py::run
// Latency:    per record: 9 cycles to fetch (none when prepared), 1 to decode, then the
//             compare (when not prepared), the issue, the waiter and the trace; a LOOP 1
//             cycle after its fetch
// Interfaces: control [pulse]: start, abort_cmd, host_drop;
//             program [static]: n_tokens, entry_pc;
//             run start [pulse]: run_start (tokens loaded, shadow cleared, call count
//               read, trace cleared); next token [pulse]: tok_step; token [level]: t;
//             fetch [pulse]: fe_go; fetched [pulse]: fe_done; record [level]: rec_head
//               (word 0 [7:0]: opcode and unit);
//             compare [pulse]: cmp_go; compare result [valid-only]: cmp_done_valid,
//               cmp_done_err;
//             issue [pulse]: is_go; issue result [valid-only]: is_done_valid,
//               is_done_err, is_started (START answered: a CALL, not a WRITE);
//             ahead [pulse]: la_take; ahead status [level]: la_busy, la_prepared, la_err;
//             waiter [pulse]: wt_go; abort pending [level]: wt_abort;
//             waiter result [valid-only]: wt_done_valid, wt_done_err, wt_done_info;
//             trace [valid-only]: tr_valid, tr_call, tr_err;
//             trace written [pulse]: tr_written;
//             status [level]: busy, done, error, code, pc, calls, err_info, dropped
// Testbench:  tb/op_seq
// Parameters: none (module parameters REC_AW, N_UNITS, ERR_W, WORD, HEAD_W, UNIT_W)

module op_seq_step #(
    parameter int unsigned REC_AW  = 9,   // log2 records in the program store
    parameter int unsigned N_UNITS = 3,   // units behind the unit select
    parameter int unsigned ERR_W   = 4,   // halt code bits
    parameter int unsigned WORD    = 32,  // record word bits (fixed)
    parameter int unsigned HEAD_W  = 8,   // record word 0 [7:0]: opcode, unit (fixed)
    parameter int unsigned UNIT_W  = 4    // unit index bits (record word 0 [7:4])
) (
    input logic clk,
    input logic rst_n,

    input logic            start,
    input logic            abort_cmd,
    input logic            host_drop,
    input logic [WORD-1:0] n_tokens,
    input logic [WORD-1:0] entry_pc,

    output logic            run_start,
    output logic            tok_step,
    input  logic [WORD-1:0] t,

    output logic              fe_go,
    input  logic              fe_done,
    input  logic [HEAD_W-1:0] rec_head,

    output logic             cmp_go,
    input  logic             cmp_done_valid,
    input  logic [ERR_W-1:0] cmp_done_err,
    output logic             is_go,
    input  logic             is_done_valid,
    input  logic [ERR_W-1:0] is_done_err,
    input  logic             is_started,

    output logic             la_take,
    input  logic             la_busy,
    input  logic             la_prepared,
    input  logic [ERR_W-1:0] la_err,

    output logic             wt_go,
    output logic             wt_abort,
    input  logic             wt_done_valid,
    input  logic [ERR_W-1:0] wt_done_err,
    input  logic [ WORD-1:0] wt_done_info,

    output logic             tr_valid,
    output logic [ WORD-1:0] tr_call,
    output logic [ERR_W-1:0] tr_err,
    input  logic             tr_written,

    output logic             busy,
    output logic             done,
    output logic             error,
    output logic [ERR_W-1:0] code,
    output logic [ REC_AW:0] pc,
    output logic [ WORD-1:0] calls,
    output logic [ WORD-1:0] err_info,
    output logic             dropped
);

  localparam int unsigned OP_W = 4;  // opcode bits (record word 0 [3:0])
  localparam logic [OP_W-1:0] OP_CALL = 'd1;  // opcodes (model/seq.py OP_*)
  localparam logic [OP_W-1:0] OP_WRITE = 'd2;  // a register write
  localparam logic [OP_W-1:0] OP_LOOP = 'd3;  // the next token
  localparam logic [OP_W-1:0] OP_HALT = 'd4;  // the end of the program
  localparam logic [ERR_W-1:0] E_NONE = 'd0;  // halt codes (model/seq.py ERR_*)
  localparam logic [ERR_W-1:0] E_OP = 'd1;  // bad opcode
  localparam logic [ERR_W-1:0] E_UNIT = 'd2;  // unit index out of range
  localparam logic [ERR_W-1:0] E_HOST = 'd9;  // a host write was dropped
  localparam logic [ERR_W-1:0] E_ABORT = 'd10;  // aborted by the host
  localparam logic [ERR_W-1:0] E_PC = 'd11;  // PC past the program store

  typedef enum logic [3:0] {
    S_IDLE,
    S_INIT,   // the waiter reads the shell's call count (a busy shell: halted)
    S_NEXT,   // between records: the lookahead done; failed call, abort, host write, PC
    S_FETCH,  // op_seq_fetch reads the record's eight words
    S_EXEC,   // decode
    S_CMP,    // the compare queues the CALL's changed words
    S_ISSUE,  // the issue writes them and START (or the WRITE's word)
    S_WAIT,   // the waiter waits for the call (the lookahead prepares the next record)
    S_TRACE   // the trace writes the call's entry
  } state_e;

  state_e state_q, state_d;
  logic [REC_AW:0] pc_q, pc_d;
  logic [WORD-1:0] calls_q, calls_d, info_q, info_d;
  logic [ERR_W-1:0] code_q, code_d, call_err_q, call_err_d;
  logic done_q, done_d, error_q, error_d, abort_q, abort_d, drop_q, drop_d;
  logic [OP_W-1:0] op;
  logic halt, in_range, failed, stop;

  assign op = rec_head[OP_W-1:0];
  assign in_range = WORD'(rec_head[OP_W+:UNIT_W]) < N_UNITS;
  assign failed = call_err_q != E_NONE;  // the last call failed: halt once the lookahead is done
  assign stop = failed || abort_q || drop_q || pc_q[REC_AW];
  assign fe_go = state_q == S_NEXT && !la_busy && !stop && !la_prepared;
  assign busy = state_q != S_IDLE;
  assign {done, error, code, pc, calls, err_info, dropped, wt_abort, tr_call, tr_err} = {
    done_q, error_q, code_q, pc_q, calls_q, info_q, drop_q, abort_q, calls_q, wt_done_err
  };
  assign run_start = state_q == S_IDLE && start;
  assign tok_step = state_q == S_EXEC && op == OP_LOOP;
  assign la_take = state_q == S_EXEC && la_prepared;
  assign cmp_go = state_q == S_EXEC && op == OP_CALL && in_range && !la_prepared;
  assign is_go = (state_q == S_EXEC && (op == OP_WRITE
                  || (op == OP_CALL && in_range && la_prepared && la_err == E_NONE)))
              || (state_q == S_CMP && cmp_done_valid && cmp_done_err == E_NONE);
  assign wt_go = state_q == S_ISSUE && is_done_valid && is_done_err == E_NONE && is_started;
  assign tr_valid = state_q == S_WAIT && wt_done_valid;

  always_comb begin
    state_d    = state_q;
    pc_d       = pc_q;
    calls_d    = calls_q;
    info_d     = info_q;
    code_d     = code_q;
    call_err_d = call_err_q;
    done_d     = done_q;
    error_d    = error_q;
    abort_d    = (abort_q || abort_cmd) && busy;
    drop_d     = drop_q || host_drop;
    halt       = 1'b0;
    unique case (state_q)
      S_IDLE:
      if (start) begin
        {pc_d, calls_d, done_d, error_d, drop_d, abort_d} = '0;
        {code_d, call_err_d} = {E_NONE, E_NONE};
        state_d = S_INIT;
      end
      S_INIT:
      if (wt_done_valid) begin
        state_d = S_NEXT;
        if (wt_done_err != E_NONE) {halt, code_d, info_d} = {1'b1, wt_done_err, wt_done_info};
      end
      S_NEXT:  // the lookahead finishes first: nothing of it runs once halted
      if (!la_busy) begin
        state_d = la_prepared ? S_EXEC : S_FETCH;
        if (failed) {halt, code_d} = {1'b1, call_err_q};  // ERR_INFO: the waiter's
        else if (stop) begin
          halt   = 1'b1;
          code_d = abort_q ? E_ABORT : drop_q ? E_HOST : E_PC;
          info_d = WORD'(pc_q);
        end
      end
      S_FETCH: if (fe_done) state_d = S_EXEC;
      S_EXEC: begin
        state_d = la_prepared || op != OP_CALL ? S_ISSUE : S_CMP;
        info_d  = WORD'(pc_q);
        if (op == OP_LOOP) begin
          state_d = S_NEXT;
          pc_d = (t + WORD'(1) < n_tokens) ? entry_pc[REC_AW:0] : pc_q + 1'b1;
        end else if (op == OP_HALT) {halt, code_d} = {1'b1, E_NONE};
        else if (op == OP_CALL && !in_range) {halt, code_d} = {1'b1, E_UNIT};
        else if (op != OP_CALL && op != OP_WRITE) {halt, code_d} = {1'b1, E_OP};
        else if (op == OP_CALL && la_prepared && la_err != E_NONE) {halt, code_d} = {1'b1, la_err};
      end
      S_CMP:
      if (cmp_done_valid) begin
        state_d = S_ISSUE;
        if (cmp_done_err != E_NONE) {halt, code_d} = {1'b1, cmp_done_err};
      end
      S_ISSUE:
      if (is_done_valid) begin  // a CALL's START answered: its wait; a WRITE: the next
        state_d = is_started ? S_WAIT : S_NEXT;
        if (!is_started && is_done_err == E_NONE) pc_d = pc_q + 1'b1;  // failed: at it
        if (is_done_err != E_NONE) {halt, code_d} = {1'b1, is_done_err};
      end
      S_WAIT:
      if (wt_done_valid) {state_d, call_err_d, info_d} = {S_TRACE, wt_done_err, wt_done_info};
      S_TRACE:
      if (tr_written) begin
        state_d = S_NEXT;
        calls_d = calls_q + WORD'(1);
        if (!failed) pc_d = pc_q + 1'b1;
      end
      default: state_d = S_IDLE;
    endcase
    if (halt) begin
      state_d = S_IDLE;
      done_d  = code_d == E_NONE;
      error_d = code_d != E_NONE;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q    <= S_IDLE;
      pc_q       <= '0;
      calls_q    <= '0;
      code_q     <= E_NONE;
      call_err_q <= E_NONE;
      done_q     <= 1'b0;
      error_q    <= 1'b0;
      abort_q    <= 1'b0;
      drop_q     <= 1'b0;
      info_q     <= '0;
    end else begin
      state_q    <= state_d;
      pc_q       <= pc_d;
      calls_q    <= calls_d;
      code_q     <= code_d;
      call_err_q <= call_err_d;
      done_q     <= done_d;
      error_q    <= error_d;
      abort_q    <= abort_d;
      drop_q     <= drop_d;
      info_q     <= info_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, entry_pc[WORD-1:REC_AW+1]};

endmodule : op_seq_step
