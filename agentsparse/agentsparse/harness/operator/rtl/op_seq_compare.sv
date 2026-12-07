// Module:     op_seq_compare
// Function:   Compares one CALL's configuration words with the register shadow: each
//             word op_seq_walk names (from the record, or from its operand-table entry
//             in the program store, plus a token value where the record binds one) that
//             differs from the shadow's valid word is stored there and queued (dirty).
//             Writes nothing to the bus: op_seq_issue writes the queued words later, so
//             the next call can be compared while the current one runs.
// Golden:     model/seq.py::compare
// Latency:    3 cycles per configuration word (4 with a token value); done 1 cycle after
//             the last word
// Interfaces: control [pulse]: go;
//             record [static]: rec (eight words, word k at bits 32k), v (V[i] at bits 64i);
//             table read [memory]: tab_addr -> tab_data (one cycle later);
//             shadow read [memory]: sh_idx -> sh_val (one cycle later);
//             shadow held [level]: sh_held (the word at sh_idx holds a value);
//             shadow set [valid-only]: sh_set_en, sh_off, sh_wval (at sh_idx);
//             busy [level]: busy (the store and shadow read ports are its own);
//             result [valid-only]: done_valid, done_err (BAD_INDEX: nothing queued)
// Testbench:  tb/op_seq
// Parameters: N_OPND, AXIL_ADDR_W (module parameters N_ENG, TAB_AW, STORE_AW, TABLE_WORD0,
//             ERR_W, WORD, REC_W, V_W)
`include "mp_params.svh"
`include "op_params.svh"

module op_seq_compare #(
    parameter int unsigned N_ENG = 0,  // engines whose tables a CALL may write
    parameter int unsigned TAB_AW = 10,  // log2 operand-table entries
    parameter int unsigned STORE_AW = 13,  // program store word-address bits
    parameter int unsigned TABLE_WORD0 = 4096,  // first table word (model/seq.py::table_word0)
    parameter int unsigned ERR_W = 4,  // halt code bits
    parameter int unsigned WORD = 32,  // record and register word bits (fixed)
    parameter int unsigned REC_W = 256,  // a record: eight words (fixed)
    parameter int unsigned V_W = 256,  // the four 64-bit token values (fixed)
    parameter int unsigned SH_AW = $clog2(7 + 3 * `OP_N_OPND + 9 * N_ENG)  // shadow index
) (
    input logic clk,
    input logic rst_n,

    input logic             go,
    input logic [REC_W-1:0] rec,
    input logic [  V_W-1:0] v,

    output logic [STORE_AW-1:0] tab_addr,
    input  logic [    WORD-1:0] tab_data,

    output logic [          SH_AW-1:0] sh_idx,
    input  logic                       sh_held,
    input  logic [           WORD-1:0] sh_val,
    output logic                       sh_set_en,
    output logic [`MP_AXIL_ADDR_W-1:0] sh_off,
    output logic [           WORD-1:0] sh_wval,

    output logic             busy,
    output logic             done_valid,
    output logic [ERR_W-1:0] done_err
);

  localparam int unsigned VAL_W = 64;  // bits of one token value
  localparam int unsigned IDX_W = 12, KIND_W = 4;  // entry-index fields; op_seq_walk kinds
  localparam logic [IDX_W-1:0] NONE = '1;  // the empty entry (base 0, bytes 0)
  localparam logic [ERR_W-1:0] E_NONE = 'd0, E_INDEX = 'd3;
  // record word 0 (model/seq.py::encode): unit, engine block and the three binds
  localparam int unsigned UNIT_LSB = 4, ENG_BIT = 8, B_USER = 12, B_OUT = 16, B_STREAM = 20;
  localparam int unsigned BIND_W = 3, UNIT_W = 4;  // {V index, bound}; the unit index
  localparam logic [KIND_W-1:0] K_UNIT = 'd0, K_USER = 'd3, K_OUT_LO = 'd4, K_OUT_HI = 'd5;
  localparam logic [KIND_W-1:0] K_STREAM_LO = 'd7, K_STREAM_HI = 'd8;
  localparam int unsigned N_FIELDS = 5;  // entry indices: out, operands 0..3
  localparam int unsigned ENG_ENTRIES = 3;  // operand entries 1..3 per engine
  localparam int unsigned F_OUT = 4 * WORD;  // the index fields: record words 4..6
  localparam int unsigned HI = 16;  // the second index field of a record word

  typedef enum logic [2:0] {
    S_IDLE,
    S_FETCH,  // the word's table entry and shadow entry are read
    S_ADD,    // a bound word: its token value added (registered)
    S_CMP,    // its value and whether the shadow holds it, registered
    S_DEC     // differs: stored and queued; then the next word
  } state_e;

  state_e state_q, state_d;
  logic carry_q, carry_d, same_q, same_d, done_valid_q, done_valid_d;
  logic [ERR_W-1:0] err_q, err_d;
  logic [WORD-1:0] val_q, val_d, w0, src, add, cmp;
  logic [WORD:0] sum;
  logic [IDX_W-1:0] idx, eng_idx;
  logic [N_FIELDS:0][IDX_W-1:0] fields;  // and the engine block's first entry
  logic [1:0] word;
  logic [KIND_W-1:0] kind;
  logic last_cfg, bad_index, advance, bound, high;
  logic [BIND_W-1:0] vbind;
  logic [ VAL_W-1:0] vv;

  assign w0 = rec[0+:WORD];
  assign eng_idx = fields[N_FIELDS];
  always_comb  // index field f at bit 128 + 16 f: out, operands 0..3, engine block
    for (int unsigned f = 0; f <= N_FIELDS; f++) fields[f] = rec[F_OUT+HI*f+:IDX_W];
  always_comb begin
    bad_index = N_ENG != 0 && w0[ENG_BIT] && (IDX_W + 1)'(eng_idx)
        + (IDX_W + 1)'(ENG_ENTRIES * N_ENG) > (IDX_W + 1)'(1) << TAB_AW;
    for (int unsigned f = 0; f < N_FIELDS; f++)
    bad_index |= fields[f] != NONE && (IDX_W + 1)'(fields[f]) >= (IDX_W + 1)'(1) << TAB_AW;
  end

  op_seq_walk #(
      .N_ENG(N_ENG),
      .SH_AW(SH_AW)
  ) u_walk (
      .clk,
      .rst_n,
      .restart (go),
      .next    (advance),
      .out_idx (fields[0]),
      .opnd_idx(fields[N_FIELDS-1:1]),
      .eng_idx,
      .eng_on  (N_ENG != 0 && w0[ENG_BIT]),
      .off     (sh_off),
      .sh_idx,
      .idx,
      .word,
      .kind,
      .last    (last_cfg)
  );
  assign tab_addr = STORE_AW'(TABLE_WORD0) + STORE_AW'({idx, word});

  // the word's value: a record field, or its table word (0 for the empty entry), plus the
  // bound token value (a high half adds the high word and the low half's carry)
  always_comb begin
    unique case (kind)
      K_USER: vbind = w0[B_USER+:BIND_W];
      K_OUT_LO, K_OUT_HI: vbind = w0[B_OUT+:BIND_W];
      K_STREAM_LO, K_STREAM_HI: vbind = w0[B_STREAM+:BIND_W];
      default: vbind = '0;
    endcase
    bound = vbind[0];
    high  = kind == K_OUT_HI || kind == K_STREAM_HI;
    vv    = v[VAL_W*vbind[2:1]+:VAL_W];
    if (kind == K_UNIT) src = WORD'(w0[UNIT_LSB+:UNIT_W]);
    else if (kind < K_OUT_LO) src = rec[WORD*kind+:WORD];  // frames, frame bytes, cfg_user
    else src = (idx == NONE) ? '0 : tab_data;
    add = !bound ? '0 : high ? vv[VAL_W-1:WORD] : vv[WORD-1:0];
    sum = {1'b0, src} + {1'b0, add} + (WORD + 1)'(bound && high && carry_q);
  end

  assign cmp = bound ? val_q : src;
  assign busy = state_q != S_IDLE;
  assign sh_set_en = state_q == S_DEC && !same_q;
  assign sh_wval = val_q;
  assign advance = state_q == S_DEC && !last_cfg;
  assign done_valid = done_valid_q;
  assign done_err = err_q;

  always_comb begin
    state_d      = state_q;
    carry_d      = carry_q;
    same_d       = same_q;
    val_d        = val_q;
    err_d        = err_q;
    done_valid_d = 1'b0;
    unique case (state_q)
      S_IDLE:
      if (go && bad_index) {done_valid_d, err_d} = {1'b1, E_INDEX};
      else if (go) {state_d, carry_d, err_d} = {S_FETCH, 1'b0, E_NONE};
      S_FETCH: state_d = bound ? S_ADD : S_CMP;
      S_ADD: {state_d, val_d, carry_d} = {S_CMP, sum[WORD-1:0], sum[WORD]};
      S_CMP: {state_d, val_d, same_d} = {S_DEC, cmp, sh_held && sh_val == cmp};
      S_DEC:
      if (last_cfg) {state_d, done_valid_d} = {S_IDLE, 1'b1};
      else state_d = S_FETCH;
      default: state_d = S_IDLE;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q      <= S_IDLE;
      carry_q      <= 1'b0;
      same_q       <= 1'b0;
      val_q        <= '0;
      err_q        <= E_NONE;
      done_valid_q <= 1'b0;
    end else begin
      state_q      <= state_d;
      carry_q      <= carry_d;
      same_q       <= same_d;
      val_q        <= val_d;
      err_q        <= err_d;
      done_valid_q <= done_valid_d;
    end
  end

  logic unused;  // the record's spare and reserved bits
  assign unused = &{1'b0, rec};

endmodule : op_seq_compare
