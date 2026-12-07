// Module:     op_seq_walk
// Function:   Walks the configuration words of one CALL in the runtime's order
//             (csr.call_registers, then engines.table_registers): for the current word
//             its register offset, its shadow index, the operand-table entry and word it
//             comes from, what kind of word it is, and whether it is the last.
// Golden:     model/seq.py::config_walk
// Latency:    1 cycle (restart or next -> the next word's outputs)
// Interfaces: control [pulse]: restart, next;
//             entries [static]: out_idx, opnd_idx, eng_idx (12-bit record fields), eng_on
//               (the record has an engine block: the engines' words follow the operands);
//             word [level]: off, sh_idx, idx, word, kind, last
// Parameters: N_OPND, AXIL_ADDR_W (module parameters N_ENG, SH_AW, IDX_W)
`include "mp_params.svh"
`include "op_params.svh"

module op_seq_walk #(
    parameter int unsigned N_ENG = 0,  // engines whose tables a CALL writes
    parameter int unsigned SH_AW = $clog2(7 + 3 * `OP_N_OPND + 9 * N_ENG),  // shadow index bits
    parameter int unsigned IDX_W = 12,  // operand-table entry index bits (record fields)
    parameter int unsigned KIND_W = 4  // word kinds (model/seq.py WALK_KINDS)
) (
    input logic clk,
    input logic rst_n,

    input logic                        restart,
    input logic                        next,
    input logic [           IDX_W-1:0] out_idx,
    input logic [`OP_N_OPND*IDX_W-1:0] opnd_idx,
    input logic [           IDX_W-1:0] eng_idx,
    input logic                        eng_on,

    output logic [`MP_AXIL_ADDR_W-1:0] off,
    output logic [          SH_AW-1:0] sh_idx,
    output logic [          IDX_W-1:0] idx,
    output logic [                1:0] word,
    output logic [         KIND_W-1:0] kind,
    output logic                       last
);

  localparam int unsigned AW = `MP_AXIL_ADDR_W;  // register offset bits
  localparam int unsigned N_OP = `OP_N_OPND;  // the shell's operand-table entries
  localparam int unsigned ENTRY_WORDS = 3;  // words per entry; entries 1..3 per engine
  localparam int unsigned N_SCALAR = 7;  // unit, frames, frame bytes, user, out lo/hi/bytes
  localparam int unsigned N_SH = N_SCALAR + 3 * N_OP + 9 * N_ENG;  // configuration words
  localparam int unsigned E_W = (N_ENG > 1) ? $clog2(N_ENG) : 1;  // engine counter bits
  localparam int unsigned OPND_SHIFT = 4, ENG_SHIFT = 6;  // 16 B per operand, 64 B per engine
  localparam logic [AW-1:0] UNIT_SEL = 'h020, OPND0 = 'h040, ENG0 = 'h400;
  localparam logic [AW-1:0] ENTRY_BYTES = 'd12;  // an engine entry: base low, high, bytes
  localparam logic [1:0] LAST_WORD = 2'd2;  // bytes: the third word of an entry
  localparam logic [IDX_W-1:0] NONE = '1;
  // word kinds (model/seq.py WALK_KINDS): a scalar's kind is its index (unit, frames,
  // frame bytes, cfg_user, out low, out high, out bytes), then these
  localparam logic [KIND_W-1:0] K_OUT_LO = 'd4;  // the first scalar of the out entry
  localparam logic [KIND_W-1:0] K_STREAM_LO = 'd7, K_STREAM_HI = 'd8, K_TABLE = 'd9;

  logic [SH_AW-1:0] i_q, i_d;
  logic [1:0] w_q, w_d, k_q, k_d, j_q, j_d;  // word of an entry; operand; engine entry
  logic [E_W-1:0] e_q, e_d;  // engine
  logic scalar, opnd;

  assign scalar = i_q < SH_AW'(N_SCALAR);
  assign opnd   = !scalar && i_q < SH_AW'(N_SCALAR + ENTRY_WORDS * N_OP);
  assign last   = i_q == (eng_on ? SH_AW'(N_SH - 1) : SH_AW'(N_SCALAR + ENTRY_WORDS * N_OP - 1));
  assign sh_idx = i_q;
  assign word   = scalar ? 2'(i_q - SH_AW'(K_OUT_LO)) : w_q;

  always_comb begin
    if (scalar) idx = (i_q >= SH_AW'(K_OUT_LO)) ? out_idx : NONE;
    else if (opnd) idx = opnd_idx[IDX_W*k_q+:IDX_W];
    else idx = eng_idx + IDX_W'(ENTRY_WORDS * e_q) + IDX_W'(j_q);
    if (scalar) off = UNIT_SEL + AW'({i_q, 2'b00});
    else if (opnd) off = OPND0 + (AW'(k_q) << OPND_SHIFT) + AW'({w_q, 2'b00});
    else off = ENG0 + (AW'(e_q) << ENG_SHIFT) + AW'(j_q) * ENTRY_BYTES + AW'({w_q, 2'b00});
    if (scalar) kind = KIND_W'(i_q);
    else if (opnd && k_q == '0 && w_q != LAST_WORD) kind = w_q == '0 ? K_STREAM_LO : K_STREAM_HI;
    else kind = K_TABLE;
  end

  always_comb begin
    {i_d, w_d, k_d, j_d, e_d} = {i_q, w_q, k_q, j_q, e_q};
    if (restart) {i_d, w_d, k_d, j_d, e_d} = '0;
    else if (next) begin
      i_d = i_q + SH_AW'(1);
      if (!scalar) w_d = (w_q == LAST_WORD) ? 2'd0 : w_q + 2'd1;
      if (opnd && w_q == LAST_WORD) k_d = k_q + 2'd1;
      if (!scalar && !opnd && w_q == LAST_WORD) j_d = (j_q == LAST_WORD) ? 2'd0 : j_q + 2'd1;
      if (!scalar && !opnd && w_q == LAST_WORD && j_q == LAST_WORD) e_d = e_q + E_W'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      i_q <= '0;
      w_q <= '0;
      k_q <= '0;
      j_q <= '0;
      e_q <= '0;
    end else begin
      i_q <= i_d;
      w_q <= w_d;
      k_q <= k_d;
      j_q <= j_d;
      e_q <= e_d;
    end
  end

endmodule : op_seq_walk
