// Properties: spa_planes (asp prove spa_planes; live assertions in every simulation)
// prove: timeout=1800
// (two lanes since 2026-11-25: proven in 150 s at D = 128, framework 76cee64)
//
// The beat and token streams keep the valid/ready contract; no header beat is taken while
// meta_hold is high (the header the consumer reads stays put). The token's code is checked
// on two lanes, 0 and D - 1 (2026-11-25, a review: the whole D-byte code kept the
// proof from closing in 1800 s per engine; the lanes are one generate loop, so the two
// extreme lanes show the hold rule; the other lanes are not checked by this file, the
// benches compare every byte).

/* verilator lint_off UNUSEDSIGNAL */  // t_code's lanes between the two checked ones
module spa_planes_props #(
    parameter int unsigned IN_DATA_W = 1,
    parameter int unsigned IN_KIND_W = 1,
    parameter int unsigned IN_IDX_W = 1,
    parameter int unsigned IN_NP_W = 1,
    parameter int unsigned IN_NTOK_W = 1,
    parameter int unsigned T_CODE_W = 1,
    parameter int unsigned T_TOK_W = 1,
    parameter int unsigned T_OK_W = 1,
    parameter int unsigned T_LAST_W = 1,
    parameter int unsigned T_RAW_W = 1,
    parameter int unsigned T_NP_W = 1,
    parameter int unsigned T_SV_W = 1,
    parameter int unsigned T_END_W = 1,
    parameter int unsigned META_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic in_valid,
    input logic in_ready,
    input logic [IN_DATA_W-1:0] in_data,
    input logic [IN_KIND_W-1:0] in_kind,
    input logic [IN_IDX_W-1:0] in_idx,
    input logic [IN_NP_W-1:0] in_np,
    input logic [IN_NTOK_W-1:0] in_ntok,
    input logic t_valid,
    input logic t_ready,
    input logic [T_CODE_W-1:0] t_code,
    input logic [T_TOK_W-1:0] t_tok,
    input logic [T_OK_W-1:0] t_ok,
    input logic [T_LAST_W-1:0] t_last,
    input logic [T_RAW_W-1:0] t_raw,
    input logic [T_NP_W-1:0] t_np,
    input logic [T_SV_W-1:0] t_sv,
    input logic [T_END_W-1:0] t_end,
    input logic [META_W-1:0] meta,
    input logic meta_hold
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
  end

  asp_stream_in_chk #(.W($bits({in_data, in_kind, in_idx, in_np, in_ntok}))) u_in_chk (
      .clk, .rst_n, .valid(in_valid), .ready(in_ready), .data({in_data, in_kind, in_idx, in_np, in_ntok})
  );
  localparam int unsigned LANE_W = 8;  // one stored byte
  logic [2*LANE_W-1:0] t_lanes;
  assign t_lanes = {t_code[T_CODE_W-1-:LANE_W], t_code[LANE_W-1:0]};
  asp_stream_out_chk #(.W($bits({t_lanes, t_tok, t_ok, t_last, t_raw, t_np, t_sv, t_end})), .FAIR(2)) u_t_chk (
      .clk, .rst_n, .valid(t_valid), .ready(t_ready), .data({t_lanes, t_tok, t_ok, t_last, t_raw, t_np, t_sv, t_end})
  );

  // the header after a cycle with meta_hold high is the header of that cycle
  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic hold_q = 1'b0;  // meta_hold in the cycle before, after a reset
  /* verilator lint_on PROCASSINIT */
  logic [META_W-1:0] meta_q;  // meta in the cycle before
  always_ff @(posedge clk) begin
    hold_q <= rst_n && meta_hold;
    meta_q <= meta;
  end
  always @(posedge clk) begin
    if (seen_q && rst_n && hold_q) begin
      a_meta_hold : assert (meta == meta_q);
    end
    if (seen_q && rst_n) begin
      c_meta_hold : cover (meta_hold && in_valid && in_kind == '0);
    end
  end

endmodule
/* verilator lint_on UNUSEDSIGNAL */

bind spa_planes spa_planes_props #(.IN_DATA_W($bits(in_data)), .IN_KIND_W($bits(in_kind)), .IN_IDX_W($bits(in_idx)), .IN_NP_W($bits(in_np)), .IN_NTOK_W($bits(in_ntok)), .T_CODE_W($bits(t_code)), .T_TOK_W($bits(t_tok)), .T_OK_W($bits(t_ok)), .T_LAST_W($bits(t_last)), .T_RAW_W($bits(t_raw)), .T_NP_W($bits(t_np)), .T_SV_W($bits(t_sv)), .T_END_W($bits(t_end)), .META_W($bits(meta))) u_props (.*);
