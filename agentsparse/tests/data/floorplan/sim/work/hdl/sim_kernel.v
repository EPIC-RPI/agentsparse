// synthetic simulated top in the layout of a TAPA-generated top (asp floorplan)
`timescale 1 ns / 1 ps

module sim_kernel (
  ap_clk,
  ap_rst_n,
  ap_start,
  ap_done,
  ap_idle,
  ap_ready,
  k,
  res_data,
  res_valid,
  res_ready
);
  input ap_clk;
  input ap_rst_n;
  input ap_start;
  output ap_done;
  output ap_idle;
  output ap_ready;
  input [31:0] k;
  output [32:0] res_data;
  output res_valid;
  input res_ready;
  wire ap_rst_n_inv;
  wire [31:0] k_ctl;
  wire [32:0] a__din;
  wire [32:0] a__dout;
  wire a__empty_n;
  wire a__full_n;
  wire a__read;
  wire a__write;
  wire [32:0] d__din;
  wire [32:0] d__dout;
  wire d__empty_n;
  wire d__full_n;
  wire d__read;
  wire d__write;
  wire [32:0] b__din;
  wire [32:0] b__dout;
  wire b__empty_n;
  wire b__full_n;
  wire b__read;
  wire b__write;
  wire [32:0] c__din;
  wire [32:0] c__dout;
  wire c__empty_n;
  wire c__full_n;
  wire c__read;
  wire c__write;
  wire [32:0] e__din;
  wire [32:0] e__dout;
  wire e__empty_n;
  wire e__full_n;
  wire e__read;
  wire e__write;
  wire [31:0] gen_0___k__q0;
  wire gen_0__ap_start;
  wire gen_0__ap_ready;
  wire gen_0__ap_done;
  wire gen_0__ap_idle;
  wire [31:0] dbl_0___k__q0;
  wire dbl_0__ap_start;
  wire dbl_0__ap_ready;
  wire dbl_0__ap_done;
  wire dbl_0__ap_idle;
  wire [31:0] pad_0___k__q0;
  wire pad_0__ap_start;
  wire pad_0__ap_ready;
  wire pad_0__ap_done;
  wire pad_0__ap_idle;
  wire [31:0] add_0___k__q0;
  wire add_0__ap_start;
  wire add_0__ap_ready;
  wire add_0__ap_done;
  wire add_0__ap_idle;
  wire [31:0] out_0___k__q0;
  wire out_0__ap_start;
  wire out_0__ap_ready;
  wire out_0__ap_done;
  wire out_0__ap_idle;
  assign ap_rst_n_inv = ~ap_rst_n;
sim_kernel_control_s_axi #(
    .C_S_AXI_ADDR_WIDTH( 6 ),
    .C_S_AXI_DATA_WIDTH( 32 ))
control_s_axi_U(
    .ACLK(ap_clk),
    .ARESET(ap_rst_n_inv),
    .k_in(k),
    .k(k_ctl)
);
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
a
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(a__dout),
  .if_empty_n(a__empty_n),
  .if_read(a__read),
  .if_read_ce(1'b1),
  .if_din(a__din),
  .if_full_n(a__full_n),
  .if_write(a__write),
  .if_write_ce(1'b1)
);
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
d
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(d__dout),
  .if_empty_n(d__empty_n),
  .if_read(d__read),
  .if_read_ce(1'b1),
  .if_din(d__din),
  .if_full_n(d__full_n),
  .if_write(d__write),
  .if_write_ce(1'b1)
);
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
b
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(b__dout),
  .if_empty_n(b__empty_n),
  .if_read(b__read),
  .if_read_ce(1'b1),
  .if_din(b__din),
  .if_full_n(b__full_n),
  .if_write(b__write),
  .if_write_ce(1'b1)
);
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
c
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(c__dout),
  .if_empty_n(c__empty_n),
  .if_read(c__read),
  .if_read_ce(1'b1),
  .if_din(c__din),
  .if_full_n(c__full_n),
  .if_write(c__write),
  .if_write_ce(1'b1)
);
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
e
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(e__dout),
  .if_empty_n(e__empty_n),
  .if_read(e__read),
  .if_read_ce(1'b1),
  .if_din(e__din),
  .if_full_n(e__full_n),
  .if_write(e__write),
  .if_write_ce(1'b1)
);
  
gen
gen_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(gen_0__ap_start),
  .ap_done(gen_0__ap_done),
  .ap_idle(gen_0__ap_idle),
  .ap_ready(gen_0__ap_ready),
  .k(gen_0___k__q0),
  .o0_s_din(a__din),
  .o0_s_full_n(a__full_n),
  .o0_s_write(a__write),
  .o1_s_din(d__din),
  .o1_s_full_n(d__full_n),
  .o1_s_write(d__write)
);
  
dbl
dbl_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(dbl_0__ap_start),
  .ap_done(dbl_0__ap_done),
  .ap_idle(dbl_0__ap_idle),
  .ap_ready(dbl_0__ap_ready),
  .k(dbl_0___k__q0),
  .i_s_dout(a__dout),
  .i_s_empty_n(a__empty_n),
  .i_s_read(a__read),
  .o_s_din(b__din),
  .o_s_full_n(b__full_n),
  .o_s_write(b__write)
);
  
pad
pad_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(pad_0__ap_start),
  .ap_done(pad_0__ap_done),
  .ap_idle(pad_0__ap_idle),
  .ap_ready(pad_0__ap_ready),
  .k(pad_0___k__q0),
  .i_s_dout(b__dout),
  .i_s_empty_n(b__empty_n),
  .i_s_read(b__read),
  .o_s_din(c__din),
  .o_s_full_n(c__full_n),
  .o_s_write(c__write)
);
  
add
add_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(add_0__ap_start),
  .ap_done(add_0__ap_done),
  .ap_idle(add_0__ap_idle),
  .ap_ready(add_0__ap_ready),
  .k(add_0___k__q0),
  .i0_s_dout(c__dout),
  .i0_s_empty_n(c__empty_n),
  .i0_s_read(c__read),
  .i1_s_dout(d__dout),
  .i1_s_empty_n(d__empty_n),
  .i1_s_read(d__read),
  .o_s_din(e__din),
  .o_s_full_n(e__full_n),
  .o_s_write(e__write)
);
  
out
out_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(out_0__ap_start),
  .ap_done(out_0__ap_done),
  .ap_idle(out_0__ap_idle),
  .ap_ready(out_0__ap_ready),
  .k(out_0___k__q0),
  .i_s_dout(e__dout),
  .i_s_empty_n(e__empty_n),
  .i_s_read(e__read),
  .res_data(res_data),
  .res_valid(res_valid),
  .res_ready(res_ready)
);
  
sim_kernel_fsm
__tapa_fsm_unit
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(ap_start),
  .ap_done(ap_done),
  .ap_idle(ap_idle),
  .ap_ready(ap_ready),
  .k(k_ctl),
  .gen_0__ap_start(gen_0__ap_start),
  .gen_0__ap_ready(gen_0__ap_ready),
  .gen_0__ap_done(gen_0__ap_done),
  .gen_0__ap_idle(gen_0__ap_idle),
  .gen_0___k__q0(gen_0___k__q0),
  .dbl_0__ap_start(dbl_0__ap_start),
  .dbl_0__ap_ready(dbl_0__ap_ready),
  .dbl_0__ap_done(dbl_0__ap_done),
  .dbl_0__ap_idle(dbl_0__ap_idle),
  .dbl_0___k__q0(dbl_0___k__q0),
  .pad_0__ap_start(pad_0__ap_start),
  .pad_0__ap_ready(pad_0__ap_ready),
  .pad_0__ap_done(pad_0__ap_done),
  .pad_0__ap_idle(pad_0__ap_idle),
  .pad_0___k__q0(pad_0___k__q0),
  .add_0__ap_start(add_0__ap_start),
  .add_0__ap_ready(add_0__ap_ready),
  .add_0__ap_done(add_0__ap_done),
  .add_0__ap_idle(add_0__ap_idle),
  .add_0___k__q0(add_0___k__q0),
  .out_0__ap_start(out_0__ap_start),
  .out_0__ap_ready(out_0__ap_ready),
  .out_0__ap_done(out_0__ap_done),
  .out_0__ap_idle(out_0__ap_idle),
  .out_0___k__q0(out_0___k__q0)
);

endmodule
