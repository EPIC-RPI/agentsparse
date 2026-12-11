// Properties: spa_vacc (asp prove spa_vacc; live assertions in every simulation)
// prove:      G_MAX=1
//
// The weight and row streams keep the valid/ready contract. Assumed: g static during a read-out.

module spa_vacc_props #(
    parameter int unsigned GQ_W = 1,
    parameter int unsigned W_CODE_W = 1,
    parameter int unsigned W_RAW_W = 1,
    parameter int unsigned W_NP_W = 1,
    parameter int unsigned W_SV_W = 1,
    parameter int unsigned W_E_W = 1,
    parameter int unsigned W_RESC_W = 1,
    parameter int unsigned W_UP_W = 1,
    parameter int unsigned W_END_W = 1,
    parameter int unsigned R_ROW_W = 1,
    parameter int unsigned R_DEN_W = 1,
    parameter int unsigned R_QLAST_W = 1,
    parameter int unsigned R_LAST_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic [GQ_W-1:0] g,
    input logic w_valid,
    input logic w_ready,
    input logic [W_CODE_W-1:0] w_code,
    input logic [W_RAW_W-1:0] w_raw,
    input logic [W_NP_W-1:0] w_np,
    input logic [W_SV_W-1:0] w_sv,
    input logic [W_E_W-1:0] w_e,
    input logic [W_RESC_W-1:0] w_resc,
    input logic [W_UP_W-1:0] w_up,
    input logic [W_END_W-1:0] w_end,
    input logic r_valid,
    input logic r_ready,
    input logic [R_ROW_W-1:0] r_row,
    input logic [R_DEN_W-1:0] r_den,
    input logic [R_QLAST_W-1:0] r_qlast,
    input logic [R_LAST_W-1:0] r_last
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic [GQ_W-1:0] g_q = '0;  // last cycle's g
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    g_q <= g;
  end
  // the environment (spa_front): g is a frame field, held while the frame is read out
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_g_static : assume (!(r_valid && g != g_q));  // a frame field, static while read out
    end
  end

  asp_stream_in_chk #(.W($bits({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end}))) u_w_chk (
      .clk, .rst_n, .valid(w_valid), .ready(w_ready), .data({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})
  );
  asp_stream_out_chk #(.W($bits({r_row, r_den, r_qlast, r_last})), .FAIR(2)) u_r_chk (
      .clk, .rst_n, .valid(r_valid), .ready(r_ready), .data({r_row, r_den, r_qlast, r_last})
  );

endmodule

bind spa_vacc spa_vacc_props #(.GQ_W($bits(g)), .W_CODE_W($bits(w_code)), .W_RAW_W($bits(w_raw)), .W_NP_W($bits(w_np)), .W_SV_W($bits(w_sv)), .W_E_W($bits(w_e)), .W_RESC_W($bits(w_resc)), .W_UP_W($bits(w_up)), .W_END_W($bits(w_end)), .R_ROW_W($bits(r_row)), .R_DEN_W($bits(r_den)), .R_QLAST_W($bits(r_qlast)), .R_LAST_W($bits(r_last))) u_props (.*);
