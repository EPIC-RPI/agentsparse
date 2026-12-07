// Module:     op_seq_issue
// Function:   Writes one record's register words to the shell: for a CALL each word the
//             compare queued in the shadow, lowest index first (the runtime's order),
//             then START; for a WRITE its one word (plus a token value where bound), after
//             which the shadow forgets every word; a WRITE to a protected word (the
//             shell's CTRL or SOFT_RESET, the sequencer's window) is answered ERR_PROT
//             at once, nothing written.
// Golden:     model/seq.py::issue
// Latency:    per queued word 1 cycle to read it, then its bus transaction; START's
//             transaction; done 1 cycle after the last response (a protected WRITE: 1
//             cycle after go)
// Interfaces: control [pulse]: go;
//             record [static]: rec (eight words, word k at bits 32k), v (V[i] at bits 64i);
//             queue [level]: pending, rd_off, rd_val (the first queued word);
//             shadow [pulse]: taken (that word written), forget (after a WRITE);
//             result [valid-only]: done_valid, done_err, started (START answered);
//             bus [stream]: ex_valid, ex_ready, ex_write, ex_addr, ex_wdata;
//             response [valid-only]: rsp_valid, rsp_owner, rsp_rdata, rsp_err
// Testbench:  tb/op_seq
// Parameters: AXIL_ADDR_W, AXIL_DATA_W (module parameters ERR_W, WORD, REC_W, V_W)
`include "mp_params.svh"

module op_seq_issue #(
    parameter int unsigned ERR_W = 4,    // halt code bits
    parameter int unsigned WORD  = 32,   // record and register word bits (fixed)
    parameter int unsigned REC_W = 256,  // a record: eight words (fixed)
    parameter int unsigned V_W   = 256   // the four 64-bit token values (fixed)
) (
    input logic clk,
    input logic rst_n,

    input logic             go,
    input logic [REC_W-1:0] rec,
    input logic [  V_W-1:0] v,

    input  logic                       pending,
    input  logic [`MP_AXIL_ADDR_W-1:0] rd_off,
    input  logic [           WORD-1:0] rd_val,
    output logic                       taken,
    output logic                       forget,

    output logic             done_valid,
    output logic [ERR_W-1:0] done_err,
    output logic             started,

    output logic                       ex_valid,
    input  logic                       ex_ready,
    output logic                       ex_write,
    output logic [`MP_AXIL_ADDR_W-1:0] ex_addr,
    output logic [`MP_AXIL_DATA_W-1:0] ex_wdata,
    input  logic                       rsp_valid,
    input  logic                       rsp_owner,
    input  logic [`MP_AXIL_DATA_W-1:0] rsp_rdata,
    input  logic                       rsp_err
);

  localparam int unsigned VAL_W = 64;  // bits of one token value
  localparam int unsigned OP_W = 4, B_VAL = 12;  // opcode bits; a WRITE's bind (word 0)
  localparam logic [OP_W-1:0] OP_WRITE = 'd2;
  localparam int unsigned AW = `MP_AXIL_ADDR_W;
  localparam logic [AW-1:0] CTRL = 'h000, SOFT_RESET = 'h018;  // model/csr.py
  localparam logic [AW-1:0] SEQ_BASE = 'hE00, SEQ_END = 'hF00;  // model/seq.py: the window
  localparam logic [ERR_W-1:0] E_NONE = 'd0, E_AXI = 'd8, E_PROT = 'd14;

  typedef enum logic [2:0] {
    S_IDLE,
    S_PICK,   // the first queued word is addressed (or none is left: START)
    S_REQ,    // the word (or the WRITE's word) offered to the bus
    S_RSP,    // waiting for its response
    S_START,  // START offered
    S_SRSP    // waiting for START's response
  } state_e;

  state_e state_q, state_d;
  logic done_valid_q, done_valid_d, started_q, started_d, is_write, mine, prot;
  logic [ERR_W-1:0] err_q, err_d;
  logic [`MP_AXIL_ADDR_W-1:0] waddr;
  logic [WORD-1:0] wval_q, wval_d, w0;

  assign w0 = rec[0+:WORD];
  assign is_write = w0[OP_W-1:0] == OP_WRITE;
  assign waddr = rec[WORD+:`MP_AXIL_ADDR_W];
  assign mine = rsp_valid && !rsp_owner;
  // model/seq.py::protected: the word the bus sees (op_csr and op_soft_reset decode words)
  assign prot = waddr[AW-1:2] == CTRL[AW-1:2] || waddr[AW-1:2] == SOFT_RESET[AW-1:2]
             || (waddr >= SEQ_BASE && waddr < SEQ_END);
  assign ex_valid = state_q == S_REQ || state_q == S_START;
  assign ex_write = 1'b1;
  assign ex_addr = state_q == S_START ? CTRL : is_write ? waddr : rd_off;
  assign ex_wdata = state_q == S_START ? WORD'(1) : is_write ? wval_q : rd_val;
  assign taken = state_q == S_RSP && mine && !rsp_err && !is_write;
  assign forget = state_q == S_RSP && mine && is_write;
  assign done_valid = done_valid_q;
  assign done_err = err_q;
  assign started = started_q;

  always_comb begin
    state_d      = state_q;
    wval_d       = wval_q;
    err_d        = err_q;
    done_valid_d = 1'b0;
    started_d    = 1'b0;
    unique case (state_q)
      S_IDLE:
      if (go && is_write && prot) {done_valid_d, err_d} = {1'b1, E_PROT};  // nothing written
      else if (go && is_write) begin  // its word as given (+ V)
        wval_d  = rec[2*WORD+:WORD] + (w0[B_VAL] ? v[VAL_W*w0[B_VAL+1+:2]+:WORD] : '0);
        state_d = S_REQ;
      end else if (go) state_d = S_PICK;
      S_PICK:  state_d = pending ? S_REQ : S_START;
      S_REQ:   if (ex_ready) state_d = S_RSP;
      S_RSP:
      if (mine) begin
        state_d = rsp_err || is_write ? S_IDLE : S_PICK;
        if (rsp_err || is_write) {done_valid_d, err_d} = {1'b1, rsp_err ? E_AXI : E_NONE};
      end
      S_START: if (ex_ready) state_d = S_SRSP;
      S_SRSP:
      if (mine) begin
        state_d = S_IDLE;
        done_valid_d = 1'b1;
        started_d = !rsp_err;
        err_d = rsp_err ? E_AXI : E_NONE;
      end
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q      <= S_IDLE;
      wval_q       <= '0;
      err_q        <= E_NONE;
      done_valid_q <= 1'b0;
      started_q    <= 1'b0;
    end else begin
      state_q      <= state_d;
      wval_q       <= wval_d;
      err_q        <= err_d;
      done_valid_q <= done_valid_d;
      started_q    <= started_d;
    end
  end

  logic unused;  // the record's other words, the write responses' data
  assign unused = &{1'b0, rsp_rdata, rec};

endmodule : op_seq_issue
