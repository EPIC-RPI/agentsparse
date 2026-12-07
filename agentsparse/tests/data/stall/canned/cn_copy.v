// Small copy tasks with Vitis HLS's port names, written for tests/test_stall_sim.py to pin
// what the stall bench promises. Each copies n words of in to out_r (ap_fifo, ap_ctrl_hs
// unless said otherwise):
//   cn_copy_nodone   copies, but never raises ap_done: a run must not pass;
//   cn_copy_noempty  reads every cycle once started, ignoring in_empty_n: right only while
//                    the input never has a gap;
//   cn_copy_lateread decides to read from in_empty_n registered a cycle earlier, at most
//                    every other cycle: right against a real FIFO, whose empty_n never
//                    falls without a read, wrong if the bench withdraws an offered word;
//   cn_copy_regfull  writes from out_r_full_n registered a cycle earlier, at most every
//                    other cycle: right against a real FIFO, whose full_n never falls
//                    without a write;
//   cn_copy_chain    ap_ctrl_chain: ap_done held until ap_continue.
`timescale 1ns / 1ps
`default_nettype none
module cn_copy_core #(
  parameter MODE = 0  // 0 plain, 1 no ap_done, 2 ignores empty_n, 3 late read, 4 late full
) (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] in_dout,
  input  wire        in_empty_n,
  output wire        in_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] n
);
  reg busy, done_q, have, armed, full_q, wrote_q;
  reg [31:0] left, word;
  // a word is read into `word` (have), then written out
  wire want = busy && left != 32'd0 && !have;
  wire rd_plain = want && in_empty_n;
  wire rd_noempty = want;
  wire rd_late = want && armed;  // no look at in_empty_n in this cycle
  assign in_read = MODE == 2 ? rd_noempty : MODE == 3 ? rd_late : rd_plain;
  wire wr_ok = MODE == 4 ? full_q && !wrote_q : out_r_full_n;
  assign out_r_write = have && wr_ok;
  assign out_r_din = word;
  assign ap_ready = ap_start && !busy;
  assign ap_idle = !busy;
  assign ap_done = MODE == 1 ? 1'b0 : done_q;
  always @(posedge ap_clk) begin
    if (ap_rst) begin
      busy <= 1'b0; done_q <= 1'b0; have <= 1'b0; armed <= 1'b0;
      full_q <= 1'b0; wrote_q <= 1'b0;
      left <= 32'd0; word <= 32'd0;
    end else begin
      done_q <= 1'b0;
      full_q <= out_r_full_n;
      wrote_q <= out_r_write;
      armed <= want && !armed && in_empty_n;  // seen offered now: read next cycle
      if (ap_start && !busy) begin
        busy <= 1'b1;
        left <= n;
      end else if (busy && left == 32'd0 && !have) begin
        busy <= 1'b0;
        done_q <= 1'b1;
      end
      if (in_read) begin
        have <= 1'b1;
        word <= in_dout;
        armed <= 1'b0;
      end
      if (out_r_write) begin
        have <= 1'b0;
        left <= left - 32'd1;
      end
    end
  end
endmodule

`define CN_COPY_PORTS \
  input  wire        ap_clk, \
  input  wire        ap_rst, \
  input  wire        ap_start, \
  output wire        ap_done, \
  output wire        ap_idle, \
  output wire        ap_ready, \
  input  wire [31:0] in_dout, \
  input  wire        in_empty_n, \
  output wire        in_read, \
  output wire [31:0] out_r_din, \
  input  wire        out_r_full_n, \
  output wire        out_r_write, \
  input  wire [31:0] n

module cn_copy_nodone (`CN_COPY_PORTS);
  cn_copy_core #(.MODE(1)) u (.*);
endmodule

module cn_copy_noempty (`CN_COPY_PORTS);
  cn_copy_core #(.MODE(2)) u (.*);
endmodule

module cn_copy_lateread (`CN_COPY_PORTS);
  cn_copy_core #(.MODE(3)) u (.*);
endmodule

module cn_copy_regfull (`CN_COPY_PORTS);
  cn_copy_core #(.MODE(4)) u (.*);
endmodule

module cn_copy_chain (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  input  wire        ap_continue,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] in_dout,
  input  wire        in_empty_n,
  output wire        in_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] n
);
  wire pulse;
  reg held;
  cn_copy_core #(.MODE(0)) u (.ap_clk, .ap_rst, .ap_start, .ap_done(pulse), .ap_idle,
                              .ap_ready, .in_dout, .in_empty_n, .in_read, .out_r_din,
                              .out_r_full_n, .out_r_write, .n);
  // ap_ctrl_chain: done stays high until the caller's ap_continue
  always @(posedge ap_clk) begin
    if (ap_rst) held <= 1'b0;
    else if (pulse) held <= !ap_continue;
    else if (ap_continue) held <= 1'b0;
  end
  assign ap_done = pulse || held;
endmodule
`default_nettype wire
