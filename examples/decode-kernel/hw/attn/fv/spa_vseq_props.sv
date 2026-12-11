// Properties: spa_vseq (asp prove spa_vseq; live assertions in every simulation)
// prove:      G_MAX=1
//
// The weight and read-out streams keep the valid/ready contract; a row is never read out
// while an operation is issued or still inside spa_vmul's three stages (the read-out sees
// every sum); an end marker starts no SHIFT or ADD pass, so its weights (computed by
// spa_smax_wpipe from a buffer word no key token wrote) reach only CLEAR operations, which
// use neither the weights nor the products; every shift an operation carries is 0 or 1
// bit (spa_vrf shifts by one bit; the passes repeat). Assumed: g static during a read-out.

module spa_vseq_props #(
    parameter int unsigned GQ_W = 1,
    parameter int unsigned W_W = 1,
    parameter int unsigned G_MAX = 1,
    parameter int unsigned UP_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic [GQ_W-1:0] g,
    input logic w_valid,
    input logic w_ready,
    input logic [W_W-1:0] w_all,
    input logic w_end,
    input logic op_valid,
    input logic [G_MAX*UP_W-1:0] op_up,
    input logic [1:0] state_d,
    input logic [2:0] fl_q,
    input logic r_valid,
    input logic r_ready,
    input logic r_qlast,
    input logic r_last
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic [GQ_W-1:0] g_q = '0;  // last cycle's g
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    g_q <= g;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_g_static : assume (!(r_valid && g != g_q));  // a frame field, static while read out
      a_read_drained : assert (!(r_valid && (op_valid || fl_q != '0)));
      for (int unsigned q = 0; q < G_MAX; q++) begin
        a_shift_one_bit : assert (!op_valid || op_up[q*UP_W+:UP_W] <= UP_W'(1));
      end
      a_end_no_pass : assert (!(w_valid && w_ready && w_end) || (state_d != 2'd1 && state_d != 2'd2));
    end
  end

  asp_stream_in_chk #(.W(W_W)) u_w_chk (
      .clk, .rst_n, .valid(w_valid), .ready(w_ready), .data(w_all)
  );
  asp_stream_out_chk #(.W(2), .FAIR(2)) u_r_chk (
      .clk, .rst_n, .valid(r_valid), .ready(r_ready), .data({r_qlast, r_last})
  );

endmodule

bind spa_vseq spa_vseq_props #(.GQ_W($bits(g)), .W_W($bits({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end})), .G_MAX(G_MAX), .UP_W(UP_W)) u_props (
    .clk, .rst_n, .g, .w_valid, .w_ready, .w_all({w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up, w_end}), .w_end,
    .op_valid, .op_up, .state_d(2'(state_d)), .fl_q, .r_valid, .r_ready, .r_qlast, .r_last
);
