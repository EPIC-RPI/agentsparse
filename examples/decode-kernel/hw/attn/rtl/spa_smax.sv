// Module:     spa_smax
// Function:   The online base-2 softmax between the key side and the value side, three
//             units: spa_smax_ybuf (logit buffer, entry maxima, queue of reference
//             candidates), spa_smax_ref (the reference and the rescale decision) and
//             spa_smax_wpipe (the weight of every value token).
// Golden:     model/op_spa.py::smax_weights
// Latency:    3 cycles from a value token to w_valid (LOGIT, TABLE, WEIGHT); one token per
//             cycle
// Interfaces: ctrl [pulse]: start;
//             y [stream]: y_valid, y_ready, y_y, y_tok, y_ok, y_last;
//             v [stream]: v_valid, v_ready, v_code, v_tok, v_ok, v_last, v_raw, v_np, v_sv,
//             v_end;
//             w [stream]: w_valid, w_ready, w_code, w_raw, w_np, w_sv, w_e, w_resc, w_up,
//             w_end
// Parameters: G_MAX, Y_W, FY, EXP_W, EXP_F, T, D
`include "params.svh"

module spa_smax #(
    parameter int unsigned G_MAX = `G_MAX,  // queries per frame
    parameter int unsigned Y_W = `Y_W,  // bits of a logit
    parameter int unsigned FY = `FY,  // fractional bits of a logit
    parameter int unsigned EXP_W = `EXP_W,  // table entries are EXP_W + 1 bits
    parameter int unsigned EXP_F = `EXP_F,  // table index bits
    parameter int unsigned TOK_W = $clog2(`T),  // bits of a token index
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned SV_W = 16,  // bits of a value scale
    parameter int unsigned UP_W = 6,  // bits of a rescale shift (63 at most)
    parameter int unsigned CODE_W = 8 * `D,  // a token's stored bytes
    parameter int unsigned REF_W = Y_W - FY + 1  // bits of a reference (mb, m)
) (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic y_valid,
    output logic y_ready,
    input logic [G_MAX*Y_W-1:0] y_y,
    input logic [TOK_W-1:0] y_tok,
    input logic y_ok,
    input logic y_last,
    input logic v_valid,
    output logic v_ready,
    input logic [CODE_W-1:0] v_code,
    input logic [TOK_W-1:0] v_tok,
    input logic v_ok,
    input logic v_last,
    input logic v_raw,
    input logic [NP_W-1:0] v_np,
    input logic [SV_W-1:0] v_sv,
    input logic v_end,
    output logic w_valid,
    input logic w_ready,
    output logic [CODE_W-1:0] w_code,
    output logic w_raw,
    output logic [NP_W-1:0] w_np,
    output logic [SV_W-1:0] w_sv,
    output logic [G_MAX*(EXP_W+1)-1:0] w_e,
    output logic w_resc,
    output logic [G_MAX*UP_W-1:0] w_up,
    output logic w_end
);

  logic ref_valid, first_take, done, rd_par, resc;
  logic [G_MAX*REF_W-1:0] mb, m;  // the queued entry's candidate; the frame's reference
  logic [G_MAX*UP_W-1:0] up;
  logic [TOK_W:0] rd_addr;
  logic [G_MAX*Y_W-1:0] rd_data;

  spa_smax_ybuf #(
      .G_MAX(G_MAX),
      .Y_W  (Y_W),
      .FY   (FY),
      .TOK_W(TOK_W),
      .REF_W(REF_W)
  ) u_ybuf (
      .clk,
      .rst_n,
      .start,
      .y_valid,
      .y_ready,
      .y_y,
      .y_tok,
      .y_ok,
      .y_last,
      .ref_valid,
      .ref_ready(first_take),
      .ref_mb   (mb),
      .free     (done),
      .rd_par,
      .rd_addr,
      .rd_data
  );

  spa_smax_ref #(
      .G_MAX(G_MAX),
      .Y_W  (Y_W),
      .FY   (FY),
      .REF_W(REF_W),
      .UP_W (UP_W)
  ) u_ref (
      .clk,
      .rst_n,
      .start,
      .take(first_take),
      .mb,
      .up,
      .resc,
      .m
  );

  spa_smax_wpipe #(
      .G_MAX (G_MAX),
      .Y_W   (Y_W),
      .FY    (FY),
      .EXP_W (EXP_W),
      .EXP_F (EXP_F),
      .TOK_W (TOK_W),
      .NP_W  (NP_W),
      .SV_W  (SV_W),
      .UP_W  (UP_W),
      .CODE_W(CODE_W),
      .REF_W (REF_W)
  ) u_wpipe (
      .clk,
      .rst_n,
      .v_valid,
      .v_ready,
      .v_code,
      .v_tok,
      .v_ok,
      .v_last,
      .v_raw,
      .v_np,
      .v_sv,
      .v_end,
      .ref_ok(ref_valid),
      .first_take,
      .done,
      .m,
      .up,
      .resc,
      .rd_par,
      .rd_addr,
      .rd_data,
      .w_valid,
      .w_ready,
      .w_code,
      .w_raw,
      .w_np,
      .w_sv,
      .w_e,
      .w_resc,
      .w_up,
      .w_end
  );

endmodule : spa_smax
