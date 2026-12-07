// behavioural modules of the simulated top (asp floorplan tests); invented here

`timescale 1 ns / 1 ps

/* verilator lint_off WIDTHEXPAND */

/* verilator lint_off WIDTHTRUNC */

/* verilator lint_off UNUSEDSIGNAL */

/* verilator lint_off UNUSEDPARAM */

/* verilator lint_off DECLFILENAME */

/* verilator lint_off MULTITOP */

/* verilator lint_off BLKSEQ */

/* verilator lint_off UNDRIVEN */

module fifo #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1,
               parameter DEPTH = 2) (
  input clk, input reset, output [DATA_WIDTH-1:0] if_dout, output if_empty_n,
  input if_read, input if_read_ce, input [DATA_WIDTH-1:0] if_din, output if_full_n,
  input if_write, input if_write_ce);
  reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];
  reg [7:0] rp, wp, cnt;
  assign if_empty_n = cnt != 0;
  assign if_full_n = cnt < DEPTH;
  assign if_dout = mem[rp];
  wire rd = if_read && if_empty_n;
  wire wr = if_write && if_full_n;
  always @(posedge clk) begin
    if (reset) begin rp <= 0; wp <= 0; cnt <= 0; end
    else begin
      if (wr) begin mem[wp] <= if_din; wp <= (wp == DEPTH - 1) ? 0 : wp + 1; end
      if (rd) rp <= (rp == DEPTH - 1) ? 0 : rp + 1;
      cnt <= cnt + wr - rd;
    end
  end
endmodule

module relay_station #(parameter DATA_WIDTH = 1, parameter ADDR_WIDTH = 1,
                       parameter DEPTH = 2, parameter LEVEL = 2) (
  input clk, input reset, output [DATA_WIDTH-1:0] if_dout, output if_empty_n,
  input if_read, input if_read_ce, input [DATA_WIDTH-1:0] if_din, output if_full_n,
  input if_write, input if_write_ce);
  localparam CAP = DEPTH + 2 * LEVEL;
  reg [DATA_WIDTH-1:0] pd [0:LEVEL-1];
  reg pv [0:LEVEL-1];
  reg [DATA_WIDTH-1:0] mem [0:CAP-1];
  reg [7:0] rp, wp, cnt, inflight;
  integer j;
  assign if_empty_n = cnt != 0;
  assign if_full_n = (cnt + inflight) < CAP;
  assign if_dout = mem[rp];
  wire rd = if_read && if_empty_n;
  wire wr = if_write && if_full_n;
  wire arrive = pv[LEVEL-1];
  always @(posedge clk) begin
    if (reset) begin
      rp <= 0; wp <= 0; cnt <= 0; inflight <= 0;
      for (j = 0; j < LEVEL; j = j + 1) pv[j] <= 1'b0;
    end else begin
      pv[0] <= wr; pd[0] <= if_din;
      for (j = 1; j < LEVEL; j = j + 1) begin pv[j] <= pv[j-1]; pd[j] <= pd[j-1]; end
      if (arrive) begin mem[wp] <= pd[LEVEL-1]; wp <= (wp == CAP - 1) ? 0 : wp + 1; end
      if (rd) rp <= (rp == CAP - 1) ? 0 : rp + 1;
      cnt <= cnt + arrive - rd;
      inflight <= inflight + wr - arrive;
    end
  end
endmodule

module sim_kernel_control_s_axi #(parameter C_S_AXI_ADDR_WIDTH = 1,
                                   parameter C_S_AXI_DATA_WIDTH = 1) (
  input ACLK, input ARESET, input [31:0] k_in, output [31:0] k);
  assign k = k_in;
endmodule

module gen (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, output [32:0] o0_s_din, input o0_s_full_n, output o0_s_write, output [32:0] o1_s_din, input o1_s_full_n, output o1_s_write);
  reg [1:0] st;  // 0 idle, 1 run, 2 done
  reg [7:0] cnt;
  reg [31:0] kq;
  wire run = (st == 2'd1);
  wire fire = run && 1'b1 && o0_s_full_n && o1_s_full_n;
  wire [31:0] v = kq + {24'd0, cnt};
  assign ap_idle = (st == 2'd0);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == 2'd2);
  assign o0_s_write = fire;
  assign o0_s_din = {1'b0, v};
  assign o1_s_write = fire;
  assign o1_s_din = {1'b0, v};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end
    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; kq <= k; end end
    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; if (cnt == 8'd5) st <= 2'd2; end end
    else st <= 2'd0;
  end
endmodule

module dbl (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, input [32:0] i_s_dout, input i_s_empty_n, output i_s_read, output [32:0] o_s_din, input o_s_full_n, output o_s_write);
  reg [1:0] st;  // 0 idle, 1 run, 2 done
  reg [7:0] cnt;
  reg [31:0] kq;
  wire run = (st == 2'd1);
  wire fire = run && i_s_empty_n && o_s_full_n;
  wire [31:0] v = {i_s_dout[31:0], 1'b0};
  assign ap_idle = (st == 2'd0);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == 2'd2);
  assign i_s_read = fire;
  assign o_s_write = fire;
  assign o_s_din = {1'b0, v};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end
    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; kq <= k; end end
    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; if (cnt == 8'd5) st <= 2'd2; end end
    else st <= 2'd0;
  end
endmodule

module pad (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, input [32:0] i_s_dout, input i_s_empty_n, output i_s_read, output [32:0] o_s_din, input o_s_full_n, output o_s_write);
  reg [1:0] st;  // 0 idle, 1 run, 2 done
  reg [7:0] cnt;
  reg [31:0] kq;
  wire run = (st == 2'd1);
  wire fire = run && i_s_empty_n && o_s_full_n;
  wire [31:0] v = i_s_dout[31:0] + kq;
  assign ap_idle = (st == 2'd0);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == 2'd2);
  assign i_s_read = fire;
  assign o_s_write = fire;
  assign o_s_din = {1'b0, v};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end
    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; kq <= k; end end
    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; if (cnt == 8'd5) st <= 2'd2; end end
    else st <= 2'd0;
  end
endmodule

module add (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, input [32:0] i0_s_dout, input i0_s_empty_n, output i0_s_read, input [32:0] i1_s_dout, input i1_s_empty_n, output i1_s_read, output [32:0] o_s_din, input o_s_full_n, output o_s_write);
  reg [1:0] st;  // 0 idle, 1 run, 2 done
  reg [7:0] cnt;
  reg [31:0] kq;
  wire run = (st == 2'd1);
  wire fire = run && i0_s_empty_n && i1_s_empty_n && o_s_full_n;
  wire [31:0] v = i0_s_dout[31:0] + i1_s_dout[31:0];
  assign ap_idle = (st == 2'd0);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == 2'd2);
  assign i0_s_read = fire;
  assign i1_s_read = fire;
  assign o_s_write = fire;
  assign o_s_din = {1'b0, v};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end
    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; kq <= k; end end
    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; if (cnt == 8'd5) st <= 2'd2; end end
    else st <= 2'd0;
  end
endmodule

module out (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, input [32:0] i_s_dout, input i_s_empty_n, output i_s_read, output [32:0] res_data, output res_valid, input res_ready);
  reg [1:0] st;  // 0 idle, 1 run, 2 done
  reg [7:0] cnt;
  reg [31:0] kq;
  wire run = (st == 2'd1);
  wire fire = run && i_s_empty_n && res_ready;
  wire [31:0] v = i_s_dout[31:0];
  assign ap_idle = (st == 2'd0);
  assign ap_ready = ap_idle && ap_start;
  assign ap_done = (st == 2'd2);
  assign i_s_read = fire;
  assign res_valid = run && i_s_empty_n;
  assign res_data = {1'b0, v};
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin st <= 2'd0; cnt <= 8'd0; end
    else if (st == 2'd0) begin if (ap_start) begin st <= 2'd1; cnt <= 8'd0; kq <= k; end end
    else if (st == 2'd1) begin if (fire) begin cnt <= cnt + 8'd1; if (cnt == 8'd5) st <= 2'd2; end end
    else st <= 2'd0;
  end
endmodule

module sim_kernel_fsm (input ap_clk, input ap_rst_n, input ap_start, output ap_done, output ap_idle, output ap_ready, input [31:0] k, output gen_0__ap_start, input gen_0__ap_ready, input gen_0__ap_done, input gen_0__ap_idle, output [31:0] gen_0___k__q0, output dbl_0__ap_start, input dbl_0__ap_ready, input dbl_0__ap_done, input dbl_0__ap_idle, output [31:0] dbl_0___k__q0, output pad_0__ap_start, input pad_0__ap_ready, input pad_0__ap_done, input pad_0__ap_idle, output [31:0] pad_0___k__q0, output add_0__ap_start, input add_0__ap_ready, input add_0__ap_done, input add_0__ap_idle, output [31:0] add_0___k__q0, output out_0__ap_start, input out_0__ap_ready, input out_0__ap_done, input out_0__ap_idle, output [31:0] out_0___k__q0);
  reg run, done_q;
  reg [4:0] st_q, dn_q;
  reg [31:0] kq;
  wire [4:0] rdy = {out_0__ap_ready, add_0__ap_ready, pad_0__ap_ready, dbl_0__ap_ready, gen_0__ap_ready};
  wire [4:0] dn = {out_0__ap_done, add_0__ap_done, pad_0__ap_done, dbl_0__ap_done, gen_0__ap_done};
  assign ap_done = done_q;
  assign ap_ready = done_q;
  assign ap_idle = !run;
  assign gen_0__ap_start = st_q[0];
  assign gen_0___k__q0 = kq;
  assign dbl_0__ap_start = st_q[1];
  assign dbl_0___k__q0 = kq;
  assign pad_0__ap_start = st_q[2];
  assign pad_0___k__q0 = kq;
  assign add_0__ap_start = st_q[3];
  assign add_0___k__q0 = kq;
  assign out_0__ap_start = st_q[4];
  assign out_0___k__q0 = kq;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) begin run <= 1'b0; done_q <= 1'b0; st_q <= 0; dn_q <= 0; end
    else begin
      done_q <= 1'b0;
      if (!run) begin if (ap_start && !done_q) begin run <= 1'b1; st_q <= {5{1'b1}}; dn_q <= 0; kq <= k; end end
      else begin
        st_q <= st_q & ~rdy;
        dn_q <= dn_q | dn;
        if (&(dn_q | dn)) begin run <= 1'b0; done_q <= 1'b1; st_q <= 0; end
      end
    end
  end
endmodule
