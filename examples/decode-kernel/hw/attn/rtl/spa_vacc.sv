// Module:     spa_vacc
// Function:   The weighted value sums of one frame, three units in a row: spa_vseq (each
//             token to chunk operations, the read-out and clear passes), spa_vmul (the
//             products e sv v') and spa_vrf (the rotating accumulator rows and den).
// Golden:     model/op_spa.py::vacc_sums
// Latency:    D / VLANES cycles per value token (twice that with a rescale), 3 cycles to
//             the accumulator; the read-out g x D / VLANES rows as the packer takes them
// Interfaces: frame [static]: signmag, g;
//             w [stream]: w_valid, w_ready, w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up,
//             w_end;
//             r [stream]: r_valid, r_ready, r_row, r_den, r_qlast, r_last
// Parameters: D, G_MAX, VLANES, ACC_W, EXP_W
`include "params.svh"

module spa_vacc #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned VL = `VLANES,  // value channels per operation
    parameter int unsigned ACC_W = `ACC_W,  // bits of acc and den
    parameter int unsigned E_W = `EXP_W + 1,  // bits of a weight
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift
    parameter int unsigned BYTE_W = 8,  // an element
    parameter int unsigned G_W = $clog2(`G_MAX + 1),  // bits of g
    parameter int unsigned P2_W = SV_W + BYTE_W + E_W + 2  // e sv v' (spa_vmul)
) (
    input logic clk,
    input logic rst_n,
    input logic signmag,
    input logic [G_W-1:0] g,
    input logic w_valid,
    output logic w_ready,
    input logic [D*BYTE_W-1:0] w_code,
    input logic w_raw,
    input logic [NP_W-1:0] w_np,
    input logic [SV_W-1:0] w_sv,
    input logic [G_MAX*E_W-1:0] w_e,
    input logic w_resc,
    input logic [G_MAX*UP_W-1:0] w_up,
    input logic w_end,
    output logic r_valid,
    input logic r_ready,
    output logic [VL*ACC_W-1:0] r_row,
    output logic [ACC_W-1:0] r_den,
    output logic r_qlast,
    output logic r_last
);

  // an operation from spa_vseq to spa_vmul
  logic op_valid, op_first, op_raw;
  logic [1:0] op_kind;
  logic [VL*BYTE_W-1:0] op_code;
  logic [NP_W-1:0] op_np;
  logic [SV_W-1:0] op_sv;
  logic [G_MAX*E_W-1:0] op_e;
  logic [G_MAX*UP_W-1:0] op_up;
  // the same operation with its products, from spa_vmul to spa_vrf
  logic o_valid, o_soon, o_first;
  logic [1:0] o_op;
  logic [G_MAX*VL*P2_W-1:0] o_p;
  logic [G_MAX*E_W-1:0] o_e;
  logic [G_MAX*UP_W-1:0] o_up;
  // a row taken by the packer, and the query it belongs to
  logic rd_take;
  logic [G_W-1:0] rd_query;

  spa_vseq #(
      .D(D),
      .G_MAX(G_MAX),
      .VL(VL),
      .E_W(E_W),
      .NP_W(NP_W),
      .SV_W(SV_W),
      .UP_W(UP_W),
      .BYTE_W(BYTE_W),
      .G_W(G_W)
  ) u_seq (
      .clk,
      .rst_n,
      .g,
      .w_valid,
      .w_ready,
      .w_code,
      .w_raw,
      .w_np,
      .w_sv,
      .w_e,
      .w_resc,
      .w_up,
      .w_end,
      .op_valid,
      .op_kind,
      .op_first,
      .op_code,
      .op_raw,
      .op_np,
      .op_sv,
      .op_e,
      .op_up,
      .r_valid,
      .r_ready,
      .r_qlast,
      .r_last,
      .rd_take,
      .rd_query
  );

  spa_vmul #(
      .G_MAX(G_MAX),
      .VL(VL),
      .E_W(E_W),
      .NP_W(NP_W),
      .SV_W(SV_W),
      .UP_W(UP_W),
      .BYTE_W(BYTE_W),
      .P2_W(P2_W)
  ) u_mul (
      .clk,
      .rst_n,
      .in_valid(op_valid),
      .in_op(op_kind),
      .in_first(op_first),
      .in_code(op_code),
      .in_raw(op_raw),
      .in_np(op_np),
      .in_sv(op_sv),
      .in_e(op_e),
      .in_up(op_up),
      .signmag,
      .o_valid,
      .o_soon,
      .o_op,
      .o_first,
      .o_p,
      .o_e,
      .o_up
  );

  spa_vrf #(
      .D(D),
      .G_MAX(G_MAX),
      .VL(VL),
      .ACC_W(ACC_W),
      .E_W(E_W),
      .SV_W(SV_W),
      .UP_W(UP_W),
      .BYTE_W(BYTE_W),
      .G_W(G_W),
      .P2_W(P2_W)
  ) u_rf (
      .clk,
      .rst_n,
      .o_valid,
      .o_soon,
      .o_op,
      .o_first,
      .o_p,
      .o_e,
      .o_up,
      .rd_take,
      .rd_query,
      .r_row,
      .r_den
  );

  // the lane counts simulated bit-exact (contract section 4, 2026-11-24): others stop here;
  // a query is at least two rows (the row count has a bit: D = 64 takes VLANES 16 or 32)
  localparam int unsigned VL_A = 16, VL_B = 32, VL_C = 64;  // the legal VLANES
  if (!(VL == VL_A || VL == VL_B || VL == VL_C) || D / VL < 2) begin : gen_vlanes
    $error("spa_vacc: VLANES is 16, 32 or 64 and at most D / 2 (contract section 4)");
  end

endmodule : spa_vacc
