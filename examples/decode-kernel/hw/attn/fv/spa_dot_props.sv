// Properties: spa_dot (asp prove spa_dot; live assertions in every simulation)
// prove:      G_MAX=1
//
// The token and logit streams keep the valid/ready contract; with no token in the token
// register in the last two cycles the queries' chunk address is 0 (q_addr is stage A's
// chunk index, a flip-flop: since the timing revision of 2026-11-25 it trails the token register by one or two
// stages); at most TAGS + 2 tokens are taken and not yet answered (the credit that keeps
// the stages after the token register from waiting: the logit buffer holds TAGS, the
// output register two more that hold no tag).

module spa_dot_props #(
    parameter int unsigned TAGS = 1,
    parameter int unsigned K_CODE_W = 1,
    parameter int unsigned K_TOK_W = 1,
    parameter int unsigned K_OK_W = 1,
    parameter int unsigned K_LAST_W = 1,
    parameter int unsigned K_RAW_W = 1,
    parameter int unsigned K_NP_W = 1,
    parameter int unsigned Y_Y_W = 1,
    parameter int unsigned Y_TOK_W = 1,
    parameter int unsigned Y_OK_W = 1,
    parameter int unsigned Y_LAST_W = 1,
    parameter int unsigned Q_ADDR_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic k_valid,
    input logic k_ready,
    input logic [K_CODE_W-1:0] k_code,
    input logic [K_TOK_W-1:0] k_tok,
    input logic [K_OK_W-1:0] k_ok,
    input logic [K_LAST_W-1:0] k_last,
    input logic [K_RAW_W-1:0] k_raw,
    input logic [K_NP_W-1:0] k_np,
    input logic y_valid,
    input logic y_ready,
    input logic [Y_Y_W-1:0] y_y,
    input logic [Y_TOK_W-1:0] y_tok,
    input logic [Y_OK_W-1:0] y_ok,
    input logic [Y_LAST_W-1:0] y_last,
    input logic [Q_ADDR_W-1:0] q_addr,
    input logic busy
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic busy1_q = 1'b0, busy2_q = 1'b0;  // busy one and two cycles ago
  localparam int unsigned OUT_REG = 2;  // tokens in spa_dot's output register (a spill register)
  logic [$clog2(TAGS+OUT_REG+1):0] fl_q = '0;  // tokens taken and not yet answered
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    busy1_q <= busy;
    busy2_q <= busy1_q;
    if (!rst_n) fl_q <= '0;
    else fl_q <= fl_q + ($bits(fl_q))'(k_valid && k_ready) - ($bits(fl_q))'(y_valid && y_ready);
  end

  asp_stream_in_chk #(.W($bits({k_code, k_tok, k_ok, k_last, k_raw, k_np}))) u_k_chk (
      .clk, .rst_n, .valid(k_valid), .ready(k_ready), .data({k_code, k_tok, k_ok, k_last, k_raw, k_np})
  );
  asp_stream_out_chk #(.W($bits({y_y, y_tok, y_ok, y_last})), .FAIR(2)) u_y_chk (
      .clk, .rst_n, .valid(y_valid), .ready(y_ready), .data({y_y, y_tok, y_ok, y_last})
  );

  // idle: chunk 0 (the next token, taken in any cycle, starts there)
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      a_idle_chunk0 : assert (busy1_q || busy2_q || q_addr == '0);
      a_credit : assert (fl_q <= ($bits(fl_q))'(TAGS + OUT_REG));
    end
  end

endmodule

bind spa_dot spa_dot_props #(.TAGS(TAGS), .K_CODE_W($bits(k_code)), .K_TOK_W($bits(k_tok)), .K_OK_W($bits(k_ok)), .K_LAST_W($bits(k_last)), .K_RAW_W($bits(k_raw)), .K_NP_W($bits(k_np)), .Y_Y_W($bits(y_y)), .Y_TOK_W($bits(y_tok)), .Y_OK_W($bits(y_ok)), .Y_LAST_W($bits(y_last)), .Q_ADDR_W($bits(q_addr))) u_props (.*);
