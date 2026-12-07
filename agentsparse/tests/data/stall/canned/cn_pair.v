// The stall harness's deadlock class in hand-written RTL with Vitis HLS's port names
// (ap_fifo streams a, b, out_r; ap_ctrl_hs; scalar groups), written for
// tests/test_stall_sim.py. A feeder forwards G words of a into FIFO fa, then G words of
// b into fb, per group; a consumer pops fa and fb together and writes 3 a + b to out_r.
// With fa shallower than G the feeder blocks on fa while it still owes fb: a deadlock that
// a sequential C model cannot show. Tops: cn_pair (fa 2 deep: deadlocks), cn_pair_deep
// (fa G deep: passes), cn_pair_drop (fa G deep, but writes out_r without looking at
// out_r_full_n: correct at full rate, loses words under back-pressure).
`timescale 1ns / 1ps
`default_nettype none
module cn_pair_core #(
  parameter FA_DEPTH = 2,
  parameter G        = 4,
  parameter DROP     = 0
) (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] a_dout,
  input  wire        a_empty_n,
  output wire        a_read,
  input  wire [31:0] b_dout,
  input  wire        b_empty_n,
  output wire        b_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] groups
);
  reg busy, f_run, c_run, done_q;
  reg [31:0] n_groups, f_g, c_k;
  reg [7:0] f_i;
  wire fa_full_n, fa_empty_n, fb_full_n, fb_empty_n;
  wire [31:0] fa_dout, fb_dout;
  wire [7:0] fa_count, fb_count;
  wire phase_a = f_i < G;
  assign a_read = f_run && phase_a && a_empty_n && fa_full_n;
  assign b_read = f_run && !phase_a && b_empty_n && fb_full_n;
  wire f_step = a_read || b_read;
  wire c_take = c_run && fa_empty_n && fb_empty_n && (DROP != 0 || out_r_full_n);
  assign out_r_write = c_take;
  assign out_r_din = 32'd3 * fa_dout + fb_dout;
  assign ap_ready = ap_start && !busy;
  assign ap_idle = !busy;
  assign ap_done = done_q;
  always @(posedge ap_clk) begin
    if (ap_rst) begin
      busy <= 1'b0;
      f_run <= 1'b0;
      c_run <= 1'b0;
      done_q <= 1'b0;
      f_g <= 32'd0;
      f_i <= 8'd0;
      c_k <= 32'd0;
      n_groups <= 32'd0;
    end else begin
      done_q <= 1'b0;
      if (ap_start && !busy) begin
        busy <= 1'b1;
        f_run <= 1'b1;
        c_run <= 1'b1;
        n_groups <= groups;
        f_g <= 32'd0;
        f_i <= 8'd0;
        c_k <= 32'd0;
      end
      if (f_step) begin
        if (f_i == 2 * G - 1) begin
          f_i <= 8'd0;
          f_g <= f_g + 32'd1;
          if (f_g + 32'd1 == n_groups) f_run <= 1'b0;
        end else f_i <= f_i + 8'd1;
      end
      if (c_take) begin
        c_k <= c_k + 32'd1;
        if (c_k + 32'd1 == n_groups * G) c_run <= 1'b0;
      end
      if (busy && !f_run && !c_run) begin
        busy <= 1'b0;
        done_q <= 1'b1;
      end
    end
  end
  cn_fifo #(.DATA_WIDTH(32), .DEPTH(FA_DEPTH)) fa_U (
    .clk(ap_clk), .reset(ap_rst), .if_full_n(fa_full_n), .if_write(a_read), .if_din(a_dout),
    .if_empty_n(fa_empty_n), .if_read(c_take), .if_dout(fa_dout),
    .if_num_data_valid(fa_count));
  cn_fifo #(.DATA_WIDTH(32), .DEPTH(2)) fb_U (
    .clk(ap_clk), .reset(ap_rst), .if_full_n(fb_full_n), .if_write(b_read), .if_din(b_dout),
    .if_empty_n(fb_empty_n), .if_read(c_take), .if_dout(fb_dout),
    .if_num_data_valid(fb_count));
endmodule

module cn_pair (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] a_dout,
  input  wire        a_empty_n,
  output wire        a_read,
  input  wire [31:0] b_dout,
  input  wire        b_empty_n,
  output wire        b_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] groups
);
  cn_pair_core #(.FA_DEPTH(2)) u_core (.*);
endmodule

module cn_pair_deep (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] a_dout,
  input  wire        a_empty_n,
  output wire        a_read,
  input  wire [31:0] b_dout,
  input  wire        b_empty_n,
  output wire        b_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] groups
);
  cn_pair_core #(.FA_DEPTH(4)) u_core (.*);
endmodule

module cn_pair_drop (
  input  wire        ap_clk,
  input  wire        ap_rst,
  input  wire        ap_start,
  output wire        ap_done,
  output wire        ap_idle,
  output wire        ap_ready,
  input  wire [31:0] a_dout,
  input  wire        a_empty_n,
  output wire        a_read,
  input  wire [31:0] b_dout,
  input  wire        b_empty_n,
  output wire        b_read,
  output wire [31:0] out_r_din,
  input  wire        out_r_full_n,
  output wire        out_r_write,
  input  wire [31:0] groups
);
  cn_pair_core #(.FA_DEPTH(4), .DROP(1)) u_core (.*);
endmodule
`default_nettype wire
