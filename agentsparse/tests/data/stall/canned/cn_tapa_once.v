// A task with TAPA's port names written for tests/test_stall_sim.py (one istream and one
// ostream of 33-bit words; ap_ctrl ports as a detached task has them): copies its input to
// its output while ap_start is high, but only its first n words after reset; then it stops
// reading for good. Under one batch of n words it passes; given a second batch, as TAPA
// gives a detached task over kernel calls, it must fail.
`timescale 1ns / 1ps
`default_nettype none
module cn_tapa_once (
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
  reg [31:0] copied;
  wire step = ap_start && copied != n && in_s_empty_n && out_s_full_n;
  assign in_s_read = step;
  assign in_peek_read = 1'b0;
  assign out_s_write = step;
  assign out_s_din = in_s_dout;
  assign ap_ready = ap_start;
  assign ap_idle = 1'b0;
  assign ap_done = 1'b0;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) copied <= 32'd0;
    else if (step) copied <= copied + 32'd1;
  end
endmodule
`default_nettype wire
