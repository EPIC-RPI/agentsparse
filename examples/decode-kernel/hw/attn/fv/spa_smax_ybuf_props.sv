// Properties: spa_smax_ybuf (asp prove spa_smax_ybuf; live assertions in every simulation)
// prove:      G_MAX=1
//
// The logit and candidate streams keep the valid/ready contract; at most two entries are
// open and a third entry's first logit is never taken. Assumed: the value side frees only
// an entry that is open.

module spa_smax_ybuf_props #(
    parameter int unsigned Y_Y_W = 1,
    parameter int unsigned Y_TOK_W = 1,
    parameter int unsigned REF_MB_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic y_valid,
    input logic y_ready,
    input logic [Y_Y_W-1:0] y_y,
    input logic [Y_TOK_W-1:0] y_tok,
    input logic y_ok,
    input logic y_last,
    input logic ref_valid,
    input logic ref_ready,
    input logic [REF_MB_W-1:0] ref_mb,
    input logic free,
    input logic [1:0] open_q
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin  // sampled at the edge, as the module samples its inputs
    if (seen_q && rst_n) begin
      m_free_open : assume (!free || open_q != '0);
      a_open : assert (open_q <= 2'd2);
      a_no_third : assert (!(y_valid && y_ready && y_tok == '0 && open_q == 2'd2));
    end
  end

  asp_stream_in_chk #(.W($bits({y_y, y_tok, y_ok, y_last}))) u_y_chk (
      .clk, .rst_n, .valid(y_valid), .ready(y_ready), .data({y_y, y_tok, y_ok, y_last})
  );
  asp_stream_out_chk #(.W($bits(ref_mb)), .FAIR(2)) u_ref_chk (
      .clk, .rst_n, .valid(ref_valid), .ready(ref_ready), .data(ref_mb)
  );

endmodule

bind spa_smax_ybuf spa_smax_ybuf_props #(.Y_Y_W($bits(y_y)), .Y_TOK_W($bits(y_tok)), .REF_MB_W($bits(ref_mb))) u_props (.*);
