// Module:     spa_vrf
// Function:   The accumulator register file of one frame: acc (G_MAX x D int64) as D /
//             VLANES rows per query that rotate by one row per operation or row read, so
//             every operation acts on row 0 of each query: CLEAR (zero), SHIFT (acc >>= 1
//             where the query's up is not 0: spa_vseq repeats the pass) or ADD (acc += the
//             products of spa_vmul); den follows on the pass's first row.
//             The read-out offers row 0 and den of the query rd_query.
// Golden:     model/op_spa.py::vacc_sums
// Latency:    1 cycle from an operation (o_valid) to its row; a row read rotates the rows
//             at the end of the next cycle; r_row, r_den combinational from the registers
// Interfaces: o [valid-only]: o_valid, o_soon, o_op, o_first, o_p, o_e, o_up;
//             read [pulse]: rd_take, rd_query;
//             r [level]: r_row, r_den
// Parameters: D, G_MAX, VLANES, ACC_W, EXP_W
`include "params.svh"

module spa_vrf #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned VL = `VLANES,  // value channels per operation
    parameter int unsigned ACC_W = `ACC_W,  // bits of acc and den
    parameter int unsigned E_W = `EXP_W + 1,  // bits of a weight
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift
    parameter int unsigned BYTE_W = 8,  // an element
    parameter int unsigned G_W = $clog2(`G_MAX + 1),  // bits of a query index
    parameter int unsigned P2_W = SV_W + BYTE_W + E_W + 2  // e sv v' (spa_vmul)
) (
    input logic clk,
    input logic rst_n,
    input logic o_valid,
    input logic o_soon,
    input logic [1:0] o_op,
    input logic o_first,
    input logic [G_MAX*VL*P2_W-1:0] o_p,
    input logic [G_MAX*E_W-1:0] o_e,
    input logic [G_MAX*UP_W-1:0] o_up,
    input logic rd_take,
    input logic [G_W-1:0] rd_query,
    output logic [VL*ACC_W-1:0] r_row,
    output logic [ACC_W-1:0] r_den
);

  localparam int unsigned R = D / VL;  // rows per query
  localparam int unsigned ROW_W = VL * ACC_W;  // one row of one query
  localparam logic [1:0] OP_CLEAR = 2'd0, OP_SHIFT = 2'd1;  // operations (else ADD)

  logic rot_q, rot_d;
  logic [ROW_W-1:0] row, nrow;
  logic [G_MAX*R*ROW_W-1:0] acc_q, acc_d;
  logic [G_MAX*ACC_W-1:0] den_q, den_d;

  // one row rotation per operation or row read, from a flip-flop: the enable of 32k bits
  // (in the first link a LUT here drove 24,892 loads, 6.3 ns of routing). An operation's
  // valid is known a cycle early (o_soon); a row read rotates one cycle late, and spa_vseq
  // offers no row in that cycle, nor an operation a cycle after a read
  assign rot_d = o_soon || rd_take;

  // the operation on row 0 of every query, then the rotation
  always_comb begin
    acc_d = acc_q;
    den_d = den_q;
    row   = '0;
    nrow  = '0;
    for (int unsigned q = 0; q < G_MAX; q++) begin
      row  = acc_q[q*R*ROW_W+:ROW_W];
      nrow = row;
      for (int unsigned l = 0; l < VL; l++) begin
        if (o_op == OP_CLEAR) nrow[l*ACC_W+:ACC_W] = '0;
        else if (o_op == OP_SHIFT)
          nrow[l*ACC_W+:ACC_W] = $signed(row[l*ACC_W+:ACC_W]) >>> (o_up[q*UP_W+:UP_W] != '0);
        else nrow[l*ACC_W+:ACC_W] = row[l*ACC_W+:ACC_W] + ACC_W'($signed(o_p[(q*VL+l)*P2_W+:P2_W]));
      end
      if (!o_valid) nrow = row;  // a row read: the row moves on unchanged
      if (rot_q) acc_d[q*R*ROW_W+:R*ROW_W] = {nrow, acc_q[q*R*ROW_W+ROW_W+:(R-1)*ROW_W]};
      if (o_valid && o_first) begin
        den_d[q*ACC_W+:ACC_W] = (o_op == OP_CLEAR) ? '0 : (o_op == OP_SHIFT) ?
            ACC_W'($signed(den_q[q*ACC_W+:ACC_W]) >>> (o_up[q*UP_W+:UP_W] != '0)) :
            den_q[q*ACC_W+:ACC_W] + ACC_W'(o_e[q*E_W+:E_W]);
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      den_q <= '0;
      rot_q <= 1'b0;
    end else begin
      den_q <= den_d;
      rot_q <= rot_d;
    end
  end
  // why: the accumulator's reset is one zero of 32k bits (Verilator calls it a wide replication)
  /* verilator lint_off WIDTHCONCAT */
  always_ff @(posedge clk) begin
    if (!rst_n) acc_q <= '0;
    else acc_q <= acc_d;
  end
  /* verilator lint_on WIDTHCONCAT */

  always_comb begin  // the read-out: row 0 and den of query rd_query
    r_row = '0;
    r_den = '0;
    for (int unsigned q = 0; q < G_MAX; q++) begin
      if (rd_query == G_W'(q)) begin
        r_row = acc_q[q*R*ROW_W+:ROW_W];
        r_den = den_q[q*ACC_W+:ACC_W];
      end
    end
  end

endmodule : spa_vrf
