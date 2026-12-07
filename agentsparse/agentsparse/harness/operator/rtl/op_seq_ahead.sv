// Module:     op_seq_ahead
// Function:   Compare ahead: while a call runs, has the next record (PC + 1) fetched and,
//             when it is a CALL of a unit in range, compared into the register shadow,
//             so that the step only issues its queued words once the call is checked.
//             Holds the result (ready, and the compare's halt code) until the step takes
//             the record.
// Golden:     model/seq.py::run
// Latency:    1 cycle to launch, the fetch's 9 cycles, the compare's; ready 1 cycle after
// Interfaces: control [pulse]: clear (a program's start), go (the call's wait starts);
//             program counter [static]: pc (the running call's record);
//             fetch [pulse]: fe_go; fetch index [level]: fe_sel, fe_idx; fetched [pulse]:
//               fe_done; record [level]: rec_head (word 0 [7:0]: opcode and unit);
//             compare [pulse]: cmp_go; compare result [valid-only]: cmp_done_valid,
//               cmp_done_err;
//             take [pulse]: take (the step executes the prepared record);
//             status [level]: busy, prepared, err
// Testbench:  tb/op_seq
// Parameters: none (module parameters REC_AW, N_UNITS, ERR_W, HEAD_W, UNIT_W)

module op_seq_ahead #(
    parameter int unsigned REC_AW  = 9,  // log2 records in the program store
    parameter int unsigned N_UNITS = 3,  // units behind the unit select
    parameter int unsigned ERR_W   = 4,  // halt code bits
    parameter int unsigned HEAD_W  = 8,  // record word 0 [7:0]: opcode, unit (fixed)
    parameter int unsigned UNIT_W  = 4   // unit index bits (record word 0 [7:4])
) (
    input logic clk,
    input logic rst_n,

    input logic            clear,
    input logic            go,
    input logic [REC_AW:0] pc,

    output logic              fe_go,
    output logic              fe_sel,
    output logic [REC_AW-1:0] fe_idx,
    input  logic              fe_done,
    input  logic [HEAD_W-1:0] rec_head,

    output logic             cmp_go,
    input  logic             cmp_done_valid,
    input  logic [ERR_W-1:0] cmp_done_err,

    input  logic             take,
    output logic             busy,
    output logic             prepared,
    output logic [ERR_W-1:0] err
);

  localparam int unsigned OP_W = 4;  // opcode bits (record word 0 [3:0])
  localparam logic [OP_W-1:0] OP_CALL = 'd1;
  localparam logic [ERR_W-1:0] E_NONE = 'd0;

  typedef enum logic [2:0] {
    S_IDLE,
    S_LAUNCH,  // the fetch of PC + 1 started
    S_FETCH,   // its eight words read
    S_CMP,     // a CALL: compared into the shadow
    S_READY    // prepared, until the step takes it
  } state_e;

  state_e state_q, state_d;
  logic [REC_AW-1:0] idx_q, idx_d;
  logic [ERR_W-1:0] err_q, err_d;
  logic [REC_AW:0] nxt;
  logic is_call;

  assign nxt = pc + 1'b1;
  assign is_call = rec_head[OP_W-1:0] == OP_CALL
      && (UNIT_W + 1)'(rec_head[OP_W+:UNIT_W]) < (UNIT_W + 1)'(N_UNITS);
  assign fe_go = state_q == S_LAUNCH;
  assign fe_sel = state_q == S_LAUNCH || state_q == S_FETCH;
  assign fe_idx = idx_q;
  assign cmp_go = state_q == S_FETCH && fe_done && is_call;
  assign busy = state_q == S_LAUNCH || state_q == S_FETCH || state_q == S_CMP;
  assign prepared = state_q == S_READY;
  assign err = err_q;

  always_comb begin
    state_d = state_q;
    idx_d   = idx_q;
    err_d   = err_q;
    unique case (state_q)
      S_IDLE: if (go && !nxt[REC_AW]) {state_d, idx_d, err_d} = {S_LAUNCH, nxt[REC_AW-1:0], E_NONE};
      S_LAUNCH: state_d = S_FETCH;
      S_FETCH: if (fe_done) state_d = is_call ? S_CMP : S_READY;
      S_CMP: if (cmp_done_valid) {state_d, err_d} = {S_READY, cmp_done_err};
      S_READY: if (take) state_d = S_IDLE;
      default: state_d = S_IDLE;
    endcase
    if (clear) state_d = S_IDLE;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= S_IDLE;
      idx_q   <= '0;
      err_q   <= E_NONE;
    end else begin
      state_q <= state_d;
      idx_q   <= idx_d;
      err_q   <= err_d;
    end
  end

endmodule : op_seq_ahead
