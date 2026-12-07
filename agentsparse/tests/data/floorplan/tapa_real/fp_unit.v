// FpUnit, the custom-RTL task of kernel_rtl.cpp (asp floorplan tests; written for them):
// for i < n it requests word i of src (req), and writes each response plus k (out).
// Requests and responses run at once. ap_ctrl_hs with ap_ready combinational on ap_start
// (ap_ready = ap_start while idle), the handshake the floorplan's reset order must respect:
// in reset the task is idle, so it shows ap_ready without taking a job.
`timescale 1ns / 1ps
`default_nettype none
module FpUnit (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  output wire [32:0] req_s_din,
  input  wire        req_s_full_n,
  output wire        req_s_write,
  input  wire [32:0] req_peek,
  input  wire [32:0] rsp_s_dout,
  input  wire        rsp_s_empty_n,
  output wire        rsp_s_read,
  input  wire [32:0] rsp_peek_dout,
  input  wire        rsp_peek_empty_n,
  output wire        rsp_peek_read,
  output wire [32:0] out_s_din,
  input  wire        out_s_full_n,
  output wire        out_s_write,
  input  wire [32:0] out_peek,
  input  wire [31:0] n,
  input  wire [31:0] k
);
  localparam [1:0] IDLE = 2'd0, RUN = 2'd1, DONE = 2'd2;
  reg [1:0] st;
  reg [31:0] n_q, k_q, i_req, i_rsp;
  wire run = (st == RUN);
  wire issue = run && (i_req < n_q) && req_s_full_n;
  wire take = run && rsp_s_empty_n && out_s_full_n;
  assign ap_idle = (st == IDLE);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == DONE);
  assign req_s_din = {1'b0, i_req};
  assign req_s_write = issue;
  assign rsp_s_read = take;
  assign rsp_peek_read = 1'b0;
  assign out_s_din = {1'b0, rsp_s_dout[31:0] + k_q};
  assign out_s_write = take;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin
      st <= IDLE;
    end else if (st == IDLE) begin
      if (ap_start) begin
        st <= (n == 32'd0) ? DONE : RUN;
        n_q <= n; k_q <= k; i_req <= 32'd0; i_rsp <= 32'd0;
      end
    end else if (st == RUN) begin
      if (issue) i_req <= i_req + 32'd1;
      if (take) begin
        i_rsp <= i_rsp + 32'd1;
        if (i_rsp + 32'd1 == n_q) st <= DONE;
      end
    end else begin
      st <= IDLE;
    end
  end
endmodule
`default_nettype wire
