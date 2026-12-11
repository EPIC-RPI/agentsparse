// Module:     spa_vseq
// Function:   The accumulator's sequencer: turns each weighted value token into D / VLANES
//             chunk operations for spa_vmul (ADD, after SHIFT passes of one bit each, as
//             many as the token's largest rescale, when it asks for one); holds the end
//             marker until spa_vmul is empty, then
//             reads out g queries' rows (none in the cycle after a row is taken: the rows
//             rotate then), then runs a CLEAR pass.
// Golden:     model/op_spa.py::vacc_ops
// Latency:    D / VLANES cycles per value token, (1 + max up) times that with a rescale;
//             the read-out
//             g x D / VLANES rows as the packer takes them; the CLEAR pass D / VLANES cycles
// Interfaces: frame [static]: g;
//             w [stream]: w_valid, w_ready, w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up,
//             w_end;
//             op [valid-only]: op_valid, op_kind, op_first, op_code, op_raw, op_np, op_sv,
//             op_e, op_up;
//             r [stream]: r_valid, r_ready, r_qlast, r_last;
//             read [pulse]: rd_take, rd_query
// Parameters: D, G_MAX, VLANES, EXP_W
`include "params.svh"

module spa_vseq #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned VL = `VLANES,  // value channels per operation
    parameter int unsigned E_W = `EXP_W + 1,  // bits of a weight
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift
    parameter int unsigned BYTE_W = 8,  // an element
    parameter int unsigned G_W = $clog2(`G_MAX + 1)  // bits of g
) (
    input logic clk,
    input logic rst_n,
    input logic [G_W-1:0] g,
    input logic w_valid,
    output logic w_ready,
    input logic [D*BYTE_W-1:0] w_code,
    input logic w_raw,
    input logic [NP_W-1:0] w_np,
    input logic [SV_W-1:0] w_sv,
    input logic [G_MAX*E_W-1:0] w_e,
    input logic w_resc,
    input logic [G_MAX*UP_W-1:0] w_up,
    input logic w_end,
    output logic op_valid,
    output logic [1:0] op_kind,
    output logic op_first,
    output logic [VL*BYTE_W-1:0] op_code,
    output logic op_raw,
    output logic [NP_W-1:0] op_np,
    output logic [SV_W-1:0] op_sv,
    output logic [G_MAX*E_W-1:0] op_e,
    output logic [G_MAX*UP_W-1:0] op_up,
    output logic r_valid,
    input logic r_ready,
    output logic r_qlast,
    output logic r_last,
    output logic rd_take,
    output logic [G_W-1:0] rd_query
);

  localparam int unsigned R = D / VL;  // rows per query
  localparam int unsigned R_W = $clog2(R + 1);  // bits of a row count
  localparam int unsigned TOKREG_W = D * BYTE_W + 1 + NP_W + SV_W + G_MAX * (E_W + UP_W);  // held token
  localparam logic [1:0] OP_CLEAR = 2'd0, OP_SHIFT = 2'd1, OP_ADD = 2'd2;  // operations

  typedef enum logic [1:0] {
    IDLE,
    SHIFT,
    ADD,
    READ
  } state_e;

  state_e state_q, state_d;
  logic [R_W-1:0] clr_q, clr_d;  // rows of a CLEAR pass still to run, counted down from R
  logic [R_W-1:0] c_q, c_d;  // the chunk (SHIFT, ADD) or row (READ) of the pass
  logic [G_W-1:0] qs_q, qs_d;  // the query being read out
  logic [TOKREG_W-1:0] tok_q, tok_d;  // the value token: code, raw, np, sv, e, up
  logic [2:0] fl_q, fl_d;  // op_valid of the last three cycles (spa_vmul's stages)
  logic [D*BYTE_W-1:0] code;
  logic clr_first, chunk0, drain_wait, c_last, take_q, take_d;

  logic [G_MAX*UP_W-1:0] up_rem, up_next;  // the token's shifts still to run, per query
  logic more;  // another SHIFT pass after this one
  assign {code, op_raw, op_np, op_sv, op_e, up_rem} = tok_q;
  // a SHIFT pass moves each query by one bit while its shift is not done; other
  // operations carry no shift
  always_comb begin
    op_up   = '0;
    up_next = up_rem;
    more    = 1'b0;
    for (int unsigned q = 0; q < G_MAX; q++) begin
      if (up_rem[q*UP_W+:UP_W] != '0) begin
        if (state_q == SHIFT) op_up[q*UP_W+:UP_W] = UP_W'(1);
        up_next[q*UP_W+:UP_W] = up_rem[q*UP_W+:UP_W] - UP_W'(1);
      end
      if (up_rem[q*UP_W+:UP_W] > UP_W'(1)) more = 1'b1;
    end
  end
  // an end marker waits until spa_vmul holds no operation: the read-out must see every sum
  assign drain_wait = w_end && fl_q != '0;
  assign w_ready = (state_q == IDLE) && clr_q == '0 && !drain_wait;
  assign r_valid = (state_q == READ) && !take_q;  // spa_vrf rotates the cycle after a take
  assign rd_take = r_valid && r_ready;
  assign rd_query = qs_q;
  assign c_last = (c_q == R_W'(R - 1));
  // an operation on row 0 of its pass (den follows it): a CLEAR pass counts its rows down
  // from R, the other passes count chunks up from 0
  assign clr_first = (clr_q == R_W'(R));
  assign chunk0 = (c_q == '0);
  assign op_first = (op_kind == OP_CLEAR) ? clr_first : chunk0;

  always_comb begin
    state_d = state_q;
    clr_d = clr_q;
    c_d = c_q;
    qs_d = qs_q;
    tok_d = tok_q;
    op_valid = 1'b0;
    op_kind = OP_ADD;
    if (clr_q != '0) begin  // a CLEAR pass wins over every state
      {op_valid, op_kind, clr_d} = {1'b1, OP_CLEAR, clr_q - R_W'(1)};
    end else begin
      case (state_q)
        IDLE:
        if (w_valid && w_ready) begin
          tok_d = {w_code, w_raw, w_np, w_sv, w_e, w_up};
          {c_d, qs_d} = '0;
          state_d = w_end ? ((g == '0) ? IDLE : READ) : w_resc ? SHIFT : ADD;
          if (w_end && g == '0) clr_d = R_W'(R);  // the next frame starts from zero
        end
        SHIFT: begin
          {op_valid, op_kind} = {1'b1, OP_SHIFT};
          c_d = c_last ? '0 : c_q + R_W'(1);
          if (c_last) begin  // the pass is done: one bit off each shift
            tok_d[G_MAX*UP_W-1:0] = up_next;
            state_d = more ? SHIFT : ADD;
          end
        end
        ADD: begin
          {op_valid, op_kind} = {1'b1, OP_ADD};
          c_d = c_last ? '0 : c_q + R_W'(1);
          if (c_last) state_d = IDLE;
        end
        READ:  // one row of query qs_q to the packer per take
        if (rd_take) begin
          c_d = c_last ? '0 : c_q + R_W'(1);
          if (c_last) begin
            qs_d = qs_q + G_W'(1);
            if (qs_q + G_W'(1) == g) {state_d, clr_d} = {IDLE, R_W'(R)};  // then clear
          end
        end
      endcase
    end
  end

  assign fl_d   = {fl_q[1:0], op_valid};
  assign take_d = rd_take;

  always_comb begin  // the chunk c_q of the value token (a constant slice per chunk)
    op_code = '0;
    for (int unsigned ch = 0; ch < R; ch++)
    if (c_q == R_W'(ch)) op_code = code[ch*VL*BYTE_W+:VL*BYTE_W];
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      clr_q   <= '0;
      c_q     <= '0;
      qs_q    <= '0;
      fl_q    <= '0;
      tok_q   <= '0;
      take_q  <= 1'b0;
    end else begin
      state_q <= state_d;
      clr_q   <= clr_d;
      c_q     <= c_d;
      qs_q    <= qs_d;
      fl_q    <= fl_d;
      tok_q   <= tok_d;
      take_q  <= take_d;
    end
  end

  assign r_qlast = c_last;
  assign r_last  = r_qlast && (qs_q + G_W'(1) == g);

endmodule : spa_vseq
