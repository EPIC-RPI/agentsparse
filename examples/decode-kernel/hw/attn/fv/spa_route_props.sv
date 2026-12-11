// Properties: spa_route (asp prove spa_route; live assertions in every simulation)
// prove:      SEG_DEPTH=2
//
// The segment, response and three output streams keep the valid/ready contract. (The idle
// assumptions went with the header barrier, 2026-11-23.)

module spa_route_props #(
    parameter int unsigned SG_KIND_W = 1,
    parameter int unsigned SG_BEATS_W = 1,
    parameter int unsigned SG_NP_W = 1,
    parameter int unsigned SG_NTOK_W = 1,
    parameter int unsigned RSP_DATA_W = 1,
    parameter int unsigned RSP_LAST_W = 1,
    parameter int unsigned C_DATA_W = 1,
    parameter int unsigned K_DATA_W = 1,
    parameter int unsigned K_KIND_W = 1,
    parameter int unsigned K_IDX_W = 1,
    parameter int unsigned K_NP_W = 1,
    parameter int unsigned K_NTOK_W = 1,
    parameter int unsigned V_DATA_W = 1,
    parameter int unsigned V_KIND_W = 1,
    parameter int unsigned V_IDX_W = 1,
    parameter int unsigned V_NP_W = 1,
    parameter int unsigned V_NTOK_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic sg_valid,
    input logic sg_ready,
    input logic [SG_KIND_W-1:0] sg_kind,
    input logic [SG_BEATS_W-1:0] sg_beats,
    input logic [SG_NP_W-1:0] sg_np,
    input logic [SG_NTOK_W-1:0] sg_ntok,
    input logic rsp_valid,
    input logic rsp_ready,
    input logic [RSP_DATA_W-1:0] rsp_data,
    input logic [RSP_LAST_W-1:0] rsp_last,
    input logic c_valid,
    input logic c_ready,
    input logic [C_DATA_W-1:0] c_data,
    input logic k_valid,
    input logic k_ready,
    input logic [K_DATA_W-1:0] k_data,
    input logic [K_KIND_W-1:0] k_kind,
    input logic [K_IDX_W-1:0] k_idx,
    input logic [K_NP_W-1:0] k_np,
    input logic [K_NTOK_W-1:0] k_ntok,
    input logic v_valid,
    input logic v_ready,
    input logic [V_DATA_W-1:0] v_data,
    input logic [V_KIND_W-1:0] v_kind,
    input logic [V_IDX_W-1:0] v_idx,
    input logic [V_NP_W-1:0] v_np,
    input logic [V_NTOK_W-1:0] v_ntok
);


  asp_stream_in_chk #(.W($bits({sg_kind, sg_beats, sg_np, sg_ntok}))) u_sg_chk (
      .clk, .rst_n, .valid(sg_valid), .ready(sg_ready), .data({sg_kind, sg_beats, sg_np, sg_ntok})
  );
  asp_stream_in_chk #(.W($bits({rsp_data, rsp_last}))) u_rsp_chk (
      .clk, .rst_n, .valid(rsp_valid), .ready(rsp_ready), .data({rsp_data, rsp_last})
  );
  asp_stream_out_chk #(.W($bits({c_data})), .FAIR(2)) u_c_chk (
      .clk, .rst_n, .valid(c_valid), .ready(c_ready), .data({c_data})
  );
  asp_stream_out_chk #(.W($bits({k_data, k_kind, k_idx, k_np, k_ntok})), .FAIR(2)) u_k_chk (
      .clk, .rst_n, .valid(k_valid), .ready(k_ready), .data({k_data, k_kind, k_idx, k_np, k_ntok})
  );
  asp_stream_out_chk #(.W($bits({v_data, v_kind, v_idx, v_np, v_ntok})), .FAIR(2)) u_v_chk (
      .clk, .rst_n, .valid(v_valid), .ready(v_ready), .data({v_data, v_kind, v_idx, v_np, v_ntok})
  );

endmodule

bind spa_route spa_route_props #(.SG_KIND_W($bits(sg_kind)), .SG_BEATS_W($bits(sg_beats)), .SG_NP_W($bits(sg_np)), .SG_NTOK_W($bits(sg_ntok)), .RSP_DATA_W($bits(rsp_data)), .RSP_LAST_W($bits(rsp_last)), .C_DATA_W($bits(c_data)), .K_DATA_W($bits(k_data)), .K_KIND_W($bits(k_kind)), .K_IDX_W($bits(k_idx)), .K_NP_W($bits(k_np)), .K_NTOK_W($bits(k_ntok)), .V_DATA_W($bits(v_data)), .V_KIND_W($bits(v_kind)), .V_IDX_W($bits(v_idx)), .V_NP_W($bits(v_np)), .V_NTOK_W($bits(v_ntok))) u_props (.*);
