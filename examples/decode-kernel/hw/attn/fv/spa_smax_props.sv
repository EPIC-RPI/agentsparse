// Properties: spa_smax (asp prove spa_smax; live assertions in every simulation)
// prove:      G_MAX=1
//
// The logit, value-token and weight streams keep the valid/ready contract.

module spa_smax_props #(
    parameter int unsigned Y_Y_W = 1,
    parameter int unsigned Y_TOK_W = 1,
    parameter int unsigned Y_OK_W = 1,
    parameter int unsigned Y_LAST_W = 1,
    parameter int unsigned V_CODE_W = 1,
    parameter int unsigned V_TOK_W = 1,
    parameter int unsigned V_OK_W = 1,
    parameter int unsigned V_LAST_W = 1,
    parameter int unsigned V_RAW_W = 1,
    parameter int unsigned V_NP_W = 1,
    parameter int unsigned V_SV_W = 1,
    parameter int unsigned V_END_W = 1,
    parameter int unsigned W_CODE_W = 1,
    parameter int unsigned W_RAW_W = 1,
    parameter int unsigned W_NP_W = 1,
    parameter int unsigned W_SV_W = 1,
    parameter int unsigned W_E_W = 1,
    parameter int unsigned W_RESC_W = 1,
    parameter int unsigned W_UP_W = 1,
    parameter int unsigned W_END_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic y_valid,
    input logic y_ready,
    input logic [Y_Y_W-1:0] y_y,
    input logic [Y_TOK_W-1:0] y_tok,
    input logic [Y_OK_W-1:0] y_ok,
    input logic [Y_LAST_W-1:0] y_last,
    input logic v_valid,
    input logic v_ready,
    input logic [V_CODE_W-1:0] v_code,
    input logic [V_TOK_W-1:0] v_tok,
    input logic [V_OK_W-1:0] v_ok,
    input logic [V_LAST_W-1:0] v_last,
    input logic [V_RAW_W-1:0] v_raw,
    input logic [V_NP_W-1:0] v_np,
    input logic [V_SV_W-1:0] v_sv,
    input logic [V_END_W-1:0] v_end,
    input logic w_valid,
    input logic w_ready,
    input logic [W_CODE_W-1:0] w_code,
    input logic [W_RAW_W-1:0] w_raw,
    input logic [W_NP_W-1:0] w_np,
    input logic [W_SV_W-1:0] w_sv,
    input logic [W_E_W-1:0] w_e,
    input logic [W_RESC_W-1:0] w_resc,
    input logic [W_UP_W-1:0] w_up,
    input logic [W_END_W-1:0] w_end
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end

  asp_stream_in_chk #(.W($bits({y_y, y_tok, y_ok, y_last}))) u_y_chk (
      .clk, .rst_n, .valid(y_valid), .ready(y_ready), .data({y_y, y_tok, y_ok, y_last})
  );
  asp_stream_in_chk #(.W($bits({v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv, v_end}))) u_v_chk (
      .clk, .rst_n, .valid(v_valid), .ready(v_ready), .data({v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv, v_end})
  );
  asp_stream_out_chk #(.W($bits({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})), .FAIR(2)) u_w_chk (
      .clk, .rst_n, .valid(w_valid), .ready(w_ready), .data({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})
  );

endmodule

bind spa_smax spa_smax_props #(.Y_Y_W($bits(y_y)), .Y_TOK_W($bits(y_tok)), .Y_OK_W($bits(y_ok)), .Y_LAST_W($bits(y_last)), .V_CODE_W($bits(v_code)), .V_TOK_W($bits(v_tok)), .V_OK_W($bits(v_ok)), .V_LAST_W($bits(v_last)), .V_RAW_W($bits(v_raw)), .V_NP_W($bits(v_np)), .V_SV_W($bits(v_sv)), .V_END_W($bits(v_end)), .W_CODE_W($bits(w_code)), .W_RAW_W($bits(w_raw)), .W_NP_W($bits(w_np)), .W_SV_W($bits(w_sv)), .W_E_W($bits(w_e)), .W_RESC_W($bits(w_resc)), .W_UP_W($bits(w_up)), .W_END_W($bits(w_end))) u_props (.*);
