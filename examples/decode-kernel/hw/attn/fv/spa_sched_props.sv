// Properties: spa_sched (asp prove spa_sched; live assertions in every simulation)
// prove:      MAX_OUT=2
//
// The two command streams, the request and segment streams keep the valid/ready contract;
// so does the command offered to the cutter (a command offered to the busy cutter keeps
// its source); never more than MAX_OUT requests outstanding. Assumed: a completion only
// for an outstanding request.

`include "params.svh"

module spa_sched_props #(
    parameter int unsigned P_W = 1,
    parameter int unsigned C_W = 1,
    parameter int unsigned CMD_W = 1,
    parameter int unsigned REQ_ADDR_W = 1,
    parameter int unsigned REQ_BEATS_W = 1,
    parameter int unsigned SEG_KIND_W = 1,
    parameter int unsigned SEG_BEATS_W = 1,
    parameter int unsigned SEG_NP_W = 1,
    parameter int unsigned SEG_NTOK_W = 1
) (
    input logic clk,
    input logic rst_n,
    input logic cpl,
    input logic p_valid,
    input logic p_ready,
    input logic [P_W-1:0] p_cmd,
    input logic c_valid,
    input logic c_ready,
    input logic [C_W-1:0] c_cmd,
    input logic req_valid,
    input logic req_ready,
    input logic [REQ_ADDR_W-1:0] req_addr,
    input logic [REQ_BEATS_W-1:0] req_beats,
    input logic seg_valid,
    input logic seg_ready,
    input logic [SEG_KIND_W-1:0] seg_kind,
    input logic [SEG_BEATS_W-1:0] seg_beats,
    input logic [SEG_NP_W-1:0] seg_np,
    input logic [SEG_NTOK_W-1:0] seg_ntok,
    input logic cmd_valid,  // the command offered to the cutter
    input logic cmd_ready,
    input logic [CMD_W-1:0] cmd
);

  /* verilator lint_off PROCASSINIT */  // a checker register starts from a declared value
  logic seen_q = 1'b0;  // a reset has passed
  logic [7:0] out_q = '0;  // requests taken, not completed
  /* verilator lint_on PROCASSINIT */

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) out_q <= '0;
    else out_q <= out_q + 8'(req_valid && req_ready) - 8'(cpl);
  end
  always @(posedge clk) begin  // sampled at the edge, as the module samples its inputs
    if (seen_q && rst_n) begin
      m_cpl_outstanding : assume (!cpl || out_q != '0);
      a_max_out : assert (out_q <= 8'(`MAX_OUT));
    end
  end

  asp_stream_in_chk #(.W(P_W)) u_p_chk (
      .clk, .rst_n, .valid(p_valid), .ready(p_ready), .data(p_cmd)
  );
  asp_stream_in_chk #(.W(C_W)) u_c_chk (
      .clk, .rst_n, .valid(c_valid), .ready(c_ready), .data(c_cmd)
  );
  // internal: its sources leave reset idle, so the first cycle after reset is not checked
  asp_stream_out_chk #(.W(CMD_W), .FAIR(0), .RESET_LOW(1'b0)) u_cmd_chk (
      .clk, .rst_n, .valid(cmd_valid), .ready(cmd_ready), .data(cmd)
  );
  asp_stream_out_chk #(.W($bits({req_addr, req_beats})), .FAIR(2)) u_req_chk (
      .clk, .rst_n, .valid(req_valid), .ready(req_ready), .data({req_addr, req_beats})
  );
  asp_stream_out_chk #(.W($bits({seg_kind, seg_beats, seg_np, seg_ntok})), .FAIR(2)) u_seg_chk (
      .clk, .rst_n, .valid(seg_valid), .ready(seg_ready), .data({seg_kind, seg_beats, seg_np, seg_ntok})
  );

endmodule

bind spa_sched spa_sched_props #(.P_W($bits({p_kind, p_addr, p_beats, p_np, p_ntok})), .C_W($bits({c_addr, c_beats})), .CMD_W($bits({na, nb})), .REQ_ADDR_W($bits(req_addr)), .REQ_BEATS_W($bits(req_beats)), .SEG_KIND_W($bits(seg_kind)), .SEG_BEATS_W($bits(seg_beats)), .SEG_NP_W($bits(seg_np)), .SEG_NTOK_W($bits(seg_ntok))) u_props (.*, .p_cmd({p_kind, p_addr, p_beats, p_np, p_ntok}), .c_cmd({c_addr, c_beats}), .cmd({na, nb}));
