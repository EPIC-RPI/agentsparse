// Properties: spa_smax_ref (asp prove spa_smax_ref; live assertions in every simulation)
// prove:      G_MAX=1
// prove:      G_MAX=2
//
// Within a frame the reference never falls, a rescale request always carries a shift of
// at least one. Covered: a rescale.

module spa_smax_ref_props #(
    parameter int unsigned G_MAX = 1,
    parameter int unsigned REF_W = 1,
    parameter int unsigned UP_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic take,
    input logic resc,
    input logic [G_MAX*UP_W-1:0] up,
    input logic m_set_q,
    input logic [G_MAX*REF_W-1:0] m_q,
    input logic [G_MAX*REF_W-1:0] m_d
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      a_resc_shift : assert (!resc || up != '0);
      c_rescale : cover (take && resc);
    end
  end
  for (genvar g = 0; g < G_MAX; g++) begin : gen_q
    always @(posedge clk) begin
      if (seen_q && rst_n && m_set_q)
        a_never_falls : assert ($signed(m_d[g*REF_W+:REF_W]) >= $signed(m_q[g*REF_W+:REF_W]));
    end
  end

endmodule

bind spa_smax_ref spa_smax_ref_props #(.G_MAX(G_MAX), .REF_W(REF_W), .UP_W(UP_W)) u_props (.*);
