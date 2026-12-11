// Module:     spa_smax_wpipe
// Function:   The weight of every valid value token, in three stages around the exponent
//             table: LOGIT reads the token's logit y from the key side's buffer and forms
//             u = 256 m - y; TABLE reads LUT[(u >> 2) & 63]; WEIGHT gives e = LUT >> (u >> 8),
//             or 0 when u >> 8 > EXP_W + 1. Invalid tokens are dropped at the entrance; an
//             entry's first token waits for the entry's reference and carries the rescale.
// Golden:     model/op_spa.py::token_weights
// Latency:    3 cycles from a value token to w_valid (LOGIT, TABLE, WEIGHT); one token per
//             cycle
// Interfaces: v [stream]: v_valid, v_ready, v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv,
//             v_end;
//             entry [pulse]: ref_ok, first_take, done;
//             ref [level]: m, up, resc;
//             rd [memory]: rd_par, rd_addr, rd_data;
//             w [stream]: w_valid, w_ready, w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up,
//             w_end
// Parameters: G_MAX, Y_W, FY, EXP_W, EXP_F, T, D
`include "params.svh"

module spa_smax_wpipe #(
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned Y_W = `Y_W,  // bits of a logit
    parameter int unsigned FY = `FY,  // fractional bits of a logit
    parameter int unsigned EXP_W = `EXP_W,  // table entries are EXP_W + 1 bits
    parameter int unsigned EXP_F = `EXP_F,  // table index bits
    parameter int unsigned TOK_W = $clog2(`T),  // bits of a token index
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift
    parameter int unsigned CODE_W = 8 * `D,  // a token's stored bytes
    parameter int unsigned REF_W = Y_W - FY + 1  // bits of the reference
) (
    input logic clk,
    input logic rst_n,
    input logic v_valid,
    output logic v_ready,
    input logic [CODE_W-1:0] v_code,
    input logic [TOK_W-1:0] v_tok,
    input logic v_ok,
    input logic v_last,
    input logic v_raw,
    input logic [NP_W-1:0] v_np,
    input logic [SV_W-1:0] v_sv,
    input logic v_end,
    input logic ref_ok,
    output logic first_take,
    output logic done,
    input logic [G_MAX*REF_W-1:0] m,
    input logic [G_MAX*UP_W-1:0] up,
    input logic resc,
    input logic rd_par,
    output logic [TOK_W:0] rd_addr,
    input logic [G_MAX*Y_W-1:0] rd_data,
    output logic w_valid,
    input logic w_ready,
    output logic [CODE_W-1:0] w_code,
    output logic w_raw,
    output logic [NP_W-1:0] w_np,
    output logic [SV_W-1:0] w_sv,
    output logic [G_MAX*(EXP_W+1)-1:0] w_e,
    output logic w_resc,
    output logic [G_MAX*UP_W-1:0] w_up,
    output logic w_end
);

  localparam int unsigned U_W = Y_W + 2;  // bits of u = 256 m - y
  localparam int unsigned E_W = EXP_W + 1;  // bits of a weight
  localparam int unsigned N_ZERO = EXP_W + 1;  // u >> 8 above this: weight 0
  localparam int unsigned PASS_W = CODE_W + 1 + NP_W + SV_W + 1;  // code, raw, np, sv, end

  logic v_first, v_take, v_keep, load, logit_en, table_en, weight_en;
  logic [PASS_W-1:0] v_pass;  // the fields a token carries through unchanged
  logic [TOK_W:0] v_addr;  // the buffer address of the token at the entrance
  logic [G_MAX*EXP_F-1:0] idx;  // per query: table index (u >> 2) & 63 of the token in LOGIT
  logic [G_MAX*FY-1:0] sh;  // per query: u >> 8, the weight's shift
  logic [G_MAX-1:0] zero;  // per query: u >> 8 > EXP_W + 1, the weight is 0
  logic [G_MAX*E_W-1:0] lut, e;  // the table words of the token in TABLE; its weights
  // LOGIT, TABLE, WEIGHT: one token each (valid, the fields carried, the rescale request)
  logic logit_v_q, table_v_q, weight_v_q;
  logic [PASS_W-1:0] logit_pass_q, table_pass_q, weight_pass_q;
  logic [G_MAX*UP_W-1:0] logit_up_q, table_up_q, weight_up_q;
  logic logit_resc_q, logit_resc_d, table_resc_q, weight_resc_q;
  logic [TOK_W:0] logit_addr_q;  // the buffer address of the token in LOGIT
  logic [G_MAX*EXP_F-1:0] table_idx_q;
  logic [G_MAX*FY-1:0] table_sh_q;
  logic [G_MAX-1:0] table_zero_q;
  logic [G_MAX*E_W-1:0] weight_e_q;

  // a stage takes a token when it is empty or its token moves on
  assign weight_en = !weight_v_q || w_ready;
  assign table_en = !table_v_q || weight_en;
  assign logit_en = !logit_v_q || table_en;
  // an entry's first value token waits for the entry's reference (its key side has ended)
  assign v_first = v_tok == '0 && !v_end;
  assign v_ready = logit_en && (!v_first || ref_ok);
  assign v_take = v_valid && v_ready;
  assign v_keep = v_take && (v_ok || v_end);  // invalid tokens are dropped here
  assign load = logit_en && v_keep;
  assign first_take = v_take && v_first;
  assign done = v_take && v_last;
  assign v_pass = {v_code, v_raw, v_np, v_sv, v_end};
  assign v_addr = {rd_par, v_tok};

  // the rescale request: set by an entry's first token, cleared by the next token kept
  always_comb begin
    logit_resc_d = logit_resc_q;
    if (first_take) logit_resc_d = resc;
    else if (load) logit_resc_d = 1'b0;
  end

  // the buffer and the table read one cycle late (registered): each is given the address of
  // the token entering its stage, or that of the token the stage holds
  assign rd_addr = load ? v_addr : logit_addr_q;
  for (genvar g = 0; g < G_MAX; g++) begin : gen_q
    logic [U_W-1:0] u;  // 256 m - y of the token in LOGIT
    assign u = (U_W'($signed(m[g*REF_W+:REF_W])) << FY) - U_W'($signed(rd_data[g*Y_W+:Y_W]));
    assign zero[g] = (u >> FY) > U_W'(N_ZERO);
    assign sh[g*FY+:FY] = FY'(u >> FY);
    assign idx[g*EXP_F+:EXP_F] = EXP_F'(u >> (FY - EXP_F));
    spa_exp_rom u_lut (
        .clk,
        .rst_n,
        .rd_addr(table_en ? idx[g*EXP_F+:EXP_F] : table_idx_q[g*EXP_F+:EXP_F]),
        .rd_data(lut[g*E_W+:E_W])
    );
    assign e[g*E_W+:E_W] = table_zero_q[g] ? '0 : lut[g*E_W+:E_W] >> table_sh_q[g*FY+:FY];
  end

  always_ff @(posedge clk) begin  // LOGIT
    if (!rst_n) begin
      logit_v_q    <= 1'b0;
      logit_pass_q <= '0;
      logit_addr_q <= '0;
      logit_up_q   <= '0;
      logit_resc_q <= 1'b0;
    end else begin
      if (logit_en) logit_v_q <= v_keep;
      if (load) begin
        logit_pass_q <= v_pass;
        logit_addr_q <= v_addr;
      end
      if (first_take) logit_up_q <= up;
      logit_resc_q <= logit_resc_d;
    end
  end

  always_ff @(posedge clk) begin  // TABLE
    if (!rst_n) begin
      table_v_q    <= 1'b0;
      table_pass_q <= '0;
      table_up_q   <= '0;
      table_resc_q <= 1'b0;
      table_idx_q  <= '0;
      table_sh_q   <= '0;
      table_zero_q <= '0;
    end else if (table_en) begin
      table_v_q    <= logit_v_q;
      table_pass_q <= logit_pass_q;
      table_up_q   <= logit_up_q;
      table_resc_q <= logit_resc_q;
      table_idx_q  <= idx;
      table_sh_q   <= sh;
      table_zero_q <= zero;
    end
  end

  always_ff @(posedge clk) begin  // WEIGHT
    if (!rst_n) begin
      weight_v_q    <= 1'b0;
      weight_pass_q <= '0;
      weight_up_q   <= '0;
      weight_resc_q <= 1'b0;
      weight_e_q    <= '0;
    end else if (weight_en) begin
      weight_v_q    <= table_v_q;
      weight_pass_q <= table_pass_q;
      weight_up_q   <= table_up_q;
      weight_resc_q <= table_resc_q;
      weight_e_q    <= e;
    end
  end

  assign w_valid = weight_v_q;
  assign {w_code, w_raw, w_np, w_sv, w_end} = weight_pass_q;
  assign {w_e, w_resc, w_up} = {weight_e_q, weight_resc_q, weight_up_q};

endmodule : spa_smax_wpipe
