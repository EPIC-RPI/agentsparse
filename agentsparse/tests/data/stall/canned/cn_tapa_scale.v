// A task with TAPA's port names (an istream and an ostream of 33-bit words: 32 data bits
// and the end-of-transaction bit on top; the peek copies; ap_ctrl_hs; scalar n), written
// for tests/test_stall_sim.py: for n words, out = {in[32], 3 * in[31:0]}, one a cycle when
// both sides allow.
`timescale 1ns / 1ps
`default_nettype none
module cn_tapa_scale (
  input  wire        ap_clk,
  input  wire        ap_rst_n,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [32:0] in_s_dout,
  input  wire        in_s_empty_n,
  output wire        in_s_read,
  input  wire [32:0] in_peek_dout,
  input  wire        in_peek_empty_n,
  output wire        in_peek_read,
  output wire [32:0] out_s_din,
  input  wire        out_s_full_n,
  output wire        out_s_write,
  input  wire [32:0] out_peek,
  input  wire [31:0] n
);
  reg busy, done_q;
  reg [31:0] left;
  wire step = busy && left != 32'd0 && in_s_empty_n && out_s_full_n;
  assign in_s_read = step;
  assign in_peek_read = 1'b0;
  assign out_s_write = step;
  assign out_s_din = {in_s_dout[32], 32'd3 * in_s_dout[31:0]};
  assign ap_ready = ap_start && !busy;
  assign ap_idle = !busy;
  assign ap_done = done_q;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin
      busy <= 1'b0;
      done_q <= 1'b0;
      left <= 32'd0;
    end else begin
      done_q <= 1'b0;
      if (ap_start && !busy) begin
        busy <= 1'b1;
        left <= n;
      end else if (busy && left == 32'd0) begin
        busy <= 1'b0;
        done_q <= 1'b1;
      end else if (step) left <= left - 32'd1;
    end
  end
endmodule
`default_nettype wire
