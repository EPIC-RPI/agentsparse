// Properties: spa_smax_wpipe (asp prove spa_smax_wpipe; live assertions in every simulation)
// prove:      G_MAX=1
//
// The value-token and weight streams keep the valid/ready contract; no weight exceeds the
// table's first entry 2^EXP_W; an entry's first token is never taken without its
// reference; the entry pulses come only with a taken token.

module spa_smax_wpipe_props #(
    parameter int unsigned G_MAX = 1,
    parameter int unsigned EXP_W = 1,
    parameter int unsigned V_CODE_W = 1,
    parameter int unsigned V_TOK_W = 1,
    parameter int unsigned V_NP_W = 1,
    parameter int unsigned V_SV_W = 1,
    parameter int unsigned W_UP_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic v_valid,
    input logic v_ready,
    input logic [V_CODE_W-1:0] v_code,
    input logic [V_TOK_W-1:0] v_tok,
    input logic v_ok,
    input logic v_last,
    input logic v_raw,
    input logic [V_NP_W-1:0] v_np,
    input logic [V_SV_W-1:0] v_sv,
    input logic v_end,
    input logic ref_ok,
    input logic first_take,
    input logic done,
    input logic w_valid,
    input logic w_ready,
    input logic [V_CODE_W-1:0] w_code,
    input logic w_raw,
    input logic [V_NP_W-1:0] w_np,
    input logic [V_SV_W-1:0] w_sv,
    input logic [G_MAX*(EXP_W+1)-1:0] w_e,
    input logic w_resc,
    input logic [W_UP_W-1:0] w_up,
    input logic w_end
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      a_first_has_ref : assert (!first_take || ref_ok);
      a_pulses_taken : assert (!(first_take || done) || (v_valid && v_ready));
    end
  end
  for (genvar g = 0; g < G_MAX; g++) begin : gen_q
    always @(posedge clk) begin
      if (seen_q && rst_n && w_valid)
        a_e_bound : assert (w_e[g*(EXP_W+1)+:EXP_W+1] <= (EXP_W + 1)'(1 << EXP_W));
    end
  end

  asp_stream_in_chk #(.W($bits({v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv, v_end}))) u_v_chk (
      .clk, .rst_n, .valid(v_valid), .ready(v_ready), .data({v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv, v_end})
  );
  asp_stream_out_chk #(.W($bits({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})), .FAIR(2)) u_w_chk (
      .clk, .rst_n, .valid(w_valid), .ready(w_ready), .data({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})
  );

endmodule

bind spa_smax_wpipe spa_smax_wpipe_props #(.G_MAX(G_MAX), .EXP_W(EXP_W), .V_CODE_W($bits(v_code)), .V_TOK_W($bits(v_tok)), .V_NP_W($bits(v_np)), .V_SV_W($bits(v_sv)), .W_UP_W($bits(w_up))) u_props (.*);
