// The stall harness's shared producer against a task that reads b's word before a's and writes
// a + b, n words a call (ap_ctrl_hs; written for tests/test_stall_step_sim.py). Behind a real
// producer writing a then b into channels that hold a word or more it runs; with channels
// that hold none (--producer a,b@0) it deadlocks, the producer offering a while the task
// waits for b.
`timescale 1ns / 1ps
`default_nettype none
module cn_ba (
  input  wire        ap_clk, input wire ap_rst, input wire ap_start,
  output wire        ap_done, output wire ap_idle, output wire ap_ready,
  input  wire [31:0] a_dout, input wire a_empty_n, output wire a_read,
  input  wire [31:0] b_dout, input wire b_empty_n, output wire b_read,
  output wire [31:0] out_r_din, input wire out_r_full_n, output wire out_r_write,
  input  wire [31:0] n
);
  reg [1:0] st;  // 0 idle, 1 want b, 2 want a, 3 write
  reg [31:0] i, bv, s;
  reg done_q;
  assign ap_idle = st == 0;
  assign ap_done = done_q; assign ap_ready = done_q;
  assign b_read = st == 1 && b_empty_n;
  assign a_read = st == 2 && a_empty_n;
  assign out_r_write = st == 3;
  assign out_r_din = s;
  always @(posedge ap_clk) begin
    done_q <= 1'b0;
    if (ap_rst) begin st <= 0; i <= 0; end
    else case (st)
      0: if (ap_start) begin i <= 0; st <= (n == 0) ? 0 : 1; if (n == 0) done_q <= 1'b1; end
      1: if (b_empty_n) begin bv <= b_dout; st <= 2; end
      2: if (a_empty_n) begin s <= a_dout + bv; st <= 3; end
      3: if (out_r_full_n) begin
           if (i + 1 == n) begin st <= 0; done_q <= 1'b1; end else begin i <= i + 1; st <= 1; end
         end
    endcase
  end
endmodule
`default_nettype wire
