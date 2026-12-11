// Module:     spa_vmul
// Function:   The value-side products of one accumulator operation, in three registered
//             stages with no stall: VLANES lanes of spa_deq (truncated sign-magnitude or
//             two's complement, or raw int8), then p = sv v' (stage 2), then e_g p for
//             every query (stage 3). The operation's kind, first-row flag, weights and
//             shifts travel beside it.
// Golden:     model/op_spa.py::vmul_products
// Latency:    3 cycles, one operation per cycle
// Interfaces: in [valid-only]: in_valid, in_op, in_first, in_code, in_raw, in_np, in_sv,
//             in_e, in_up;
//             frame [static]: signmag;
//             o [valid-only]: o_valid, o_op, o_first, o_p, o_e, o_up;
//             soon [level]: o_soon (o_valid of the next cycle: the stages never stall)
// Parameters: G_MAX, VLANES, EXP_W
`include "params.svh"

module spa_vmul #(
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned VL = `VLANES,  // value channels per operation
    parameter int unsigned E_W = `EXP_W + 1,  // bits of a weight
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift
    parameter int unsigned BYTE_W = 8,  // an element
    parameter int unsigned P2_W = SV_W + BYTE_W + E_W + 2  // bits of e sv v'
) (
    input logic clk,
    input logic rst_n,
    input logic in_valid,
    input logic [1:0] in_op,
    input logic in_first,
    input logic [VL*BYTE_W-1:0] in_code,
    input logic in_raw,
    input logic [NP_W-1:0] in_np,
    input logic [SV_W-1:0] in_sv,
    input logic [G_MAX*E_W-1:0] in_e,
    input logic [G_MAX*UP_W-1:0] in_up,
    input logic signmag,
    output logic o_valid,
    output logic o_soon,
    output logic [1:0] o_op,
    output logic o_first,
    output logic [G_MAX*VL*P2_W-1:0] o_p,
    output logic [G_MAX*E_W-1:0] o_e,
    output logic [G_MAX*UP_W-1:0] o_up
);

  localparam int unsigned P1_W = SV_W + BYTE_W + 1;  // sv v'
  localparam int unsigned TAG_W = 2 + 1 + G_MAX * E_W + G_MAX * UP_W;  // op, first, e, up
  localparam logic [1:0] M_RAW = 2'd0, M_TWOS = 2'd2, M_SIGNMAG = 2'(3);  // spa_deq modes
  localparam logic [NP_W-1:0] NP_FULL = NP_W'(4);  // raw tokens: four planes

  logic v1_q, v1_d, v2_q, v2_d, v3_q, v3_d;
  logic [VL*BYTE_W-1:0] vv, x1_q, x1_d;
  logic [SV_W-1:0] sv1_q, sv1_d;
  logic [VL*P1_W-1:0] x2_q, x2_d;
  logic [G_MAX*VL*P2_W-1:0] x3_q, x3_d;
  logic [TAG_W-1:0] t1_q, t1_d, t2_q, t2_d, t3_q, t3_d;

  for (genvar l = 0; l < VL; l++) begin : gen_deq
    spa_deq u_deq (
        .code(in_code[l*BYTE_W+:BYTE_W]),
        .np  (in_raw ? NP_FULL : in_np),
        .mode(in_raw ? M_RAW : signmag ? M_SIGNMAG : M_TWOS),
        .lo  ('0),
        .rl  ('0),
        .val (vv[l*BYTE_W+:BYTE_W])
    );
  end

  always_comb begin
    {v1_d, v2_d, v3_d} = {in_valid, v1_q, v2_q};
    {x1_d, sv1_d, t1_d} = {vv, in_sv, in_op, in_first, in_e, in_up};
    t2_d = t1_q;
    t3_d = t2_q;
    for (int unsigned l = 0; l < VL; l++) begin
      x2_d[l*P1_W+:P1_W] = $signed({1'b0, sv1_q}) * $signed(x1_q[l*BYTE_W+:BYTE_W]);
      for (int unsigned q = 0; q < G_MAX; q++) begin
        x3_d[(q*VL+l)*P2_W+:P2_W] = $signed({1'b0, t2_q[G_MAX*UP_W+q*E_W+:E_W]}) *
            $signed(x2_q[l*P1_W+:P1_W]);
      end
    end
  end

  always_ff @(posedge clk) begin  // the stage valids
    if (!rst_n) begin
      v1_q <= 1'b0;
      v2_q <= 1'b0;
      v3_q <= 1'b0;
    end else begin
      v1_q <= v1_d;
      v2_q <= v2_d;
      v3_q <= v3_d;
    end
  end
  // the stage payloads carry no reset: they are read only under their valid, and a zero of
  // x3_q (G_MAX x VLANES x 43 bits, 11,008 at VLANES = 64) was a replication Verilator
  // refuses (WIDTHCONCAT; a review)
  always_ff @(posedge clk) begin
    x1_q  <= x1_d;
    sv1_q <= sv1_d;
    x2_q  <= x2_d;
    x3_q  <= x3_d;
    t1_q  <= t1_d;
    t2_q  <= t2_d;
    t3_q  <= t3_d;
  end

  assign o_valid = v3_q;
  assign o_soon = v2_q;
  assign {o_op, o_first, o_e, o_up} = t3_q;
  assign o_p = x3_q;

endmodule : spa_vmul
