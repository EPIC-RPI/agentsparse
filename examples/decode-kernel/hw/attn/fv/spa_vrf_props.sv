// Properties: spa_vrf (asp prove spa_vrf; live assertions in every simulation)
// prove:      G_MAX=1
//
// A row read leaves den unchanged; an operation that is not on its pass's first row leaves
// den unchanged. Assumed: an operation and a row read never come in the same cycle
// (spa_vseq reads out only when spa_vmul is empty); o_soon announces o_valid one cycle ahead
// (spa_vmul's stages never stall); a row read is followed by a cycle with no read and no
// operation (the rows rotate then: spa_vseq offers no row, and spa_vmul is empty).
// Covered: an operation, a row read.

module spa_vrf_props #(
    parameter int unsigned DEN_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic o_valid,
    input logic o_soon,
    input logic o_first,
    input logic rd_take,
    input logic [DEN_W-1:0] den_q,
    input logic [DEN_W-1:0] den_d
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic soon_q = 1'b0;  // o_soon of the last cycle
  logic take_q = 1'b0;  // rd_take of the last cycle
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    soon_q <= rst_n && o_soon;
    take_q <= rst_n && rd_take;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n) begin
      m_op_or_read : assume (!(o_valid && rd_take));
      m_soon : assume (o_valid == soon_q);
      m_soon_or_read : assume (!(o_soon && rd_take));
      m_read_gap : assume (!(take_q && rd_take));
      a_den_held : assert ((o_valid && o_first) || den_d == den_q);
      c_op : cover (o_valid);
      c_read : cover (rd_take);
    end
  end

endmodule

bind spa_vrf spa_vrf_props #(.DEN_W($bits(den_q))) u_props (.*);
