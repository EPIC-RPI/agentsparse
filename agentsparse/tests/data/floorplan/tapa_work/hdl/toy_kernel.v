// synthetic top in the layout of a TAPA-generated top (asp floorplan tests)
`timescale 1 ns / 1 ps

module toy_kernel (
  ap_clk,
  ap_rst_n,
  ap_start,
  ap_done,
  ap_idle,
  ap_ready,
  n,
  base,
  m_axi_src_ARADDR,
  m_axi_tbl_ARADDR,
  m_axi_dst_ARADDR
);
  input ap_clk;
  input ap_rst_n;
  input ap_start;
  output ap_done;
  output ap_idle;
  output ap_ready;
  input [31:0] n;
  input [63:0] base;
  output [63:0] m_axi_src_ARADDR;
  output [63:0] m_axi_tbl_ARADDR;
  output [63:0] m_axi_dst_ARADDR;
  wire ap_rst_n_inv;
  wire [31:0] scalar_n;
  wire [64:0] a__din;
  wire [64:0] a__dout;
  wire a__empty_n;
  wire a__full_n;
  wire a__read;
  wire a__write;
  wire [64:0] b__din;
  wire [64:0] b__dout;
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
  wire [32:0] d__din;
  wire [32:0] d__dout;
  wire d__empty_n;
  wire d__full_n;
  wire d__read;
  wire d__write;
  wire [128:0] e__din;
  wire [128:0] e__dout;
  wire e__empty_n;
  wire e__full_n;
  wire e__read;
  wire e__write;
  wire [32:0] f_0__din;
  wire [32:0] f_0__dout;
  wire f_0__empty_n;
  wire f_0__full_n;
  wire f_0__read;
  wire f_0__write;
  wire [16:0] e_tail__din;
  wire [16:0] e_tail__dout;
  wire e_tail__empty_n;
  wire e_tail__full_n;
  wire e_tail__read;
  wire e_tail__write;
  wire load_0__ap_start;
  wire load_0__ap_ready;
  wire load_0__ap_done;
  wire load_0__ap_idle;
  wire [31:0] scale_0___n__q0;
  wire scale_0__ap_start;
  wire scale_0__ap_ready;
  wire scale_0__ap_done;
  wire scale_0__ap_idle;
  wire [31:0] scale_1___n__q0;
  wire scale_1__ap_start;
  wire scale_1__ap_ready;
  wire scale_1__ap_done;
  wire scale_1__ap_idle;
  wire [31:0] mix_0___n__q0;
  wire [63:0] mix_0___base__q0;
  wire mix_0__ap_start;
  wire mix_0__ap_ready;
  wire mix_0__ap_done;
  wire mix_0__ap_idle;
  wire [31:0] x_store_0___n__q0;
  wire x_store_0__ap_start;
  wire x_store_0__ap_ready;
  wire x_store_0__ap_done;
  wire x_store_0__ap_idle;
  wire [31:0] store_0___n__q0;
  wire store_0__ap_start;
  wire store_0__ap_ready;
  wire store_0__ap_done;
  wire store_0__ap_idle;
  wire [63:0] tbl_read_addr__din;
  wire [63:0] m_axi_src_xbar_ARADDR;
  assign ap_rst_n_inv = ~ap_rst_n;
toy_kernel_control_s_axi #(
    .C_S_AXI_ADDR_WIDTH( 6 ),
    .C_S_AXI_DATA_WIDTH( 32 ))
control_s_axi_U(
    .ACLK(ap_clk),
    .ARESET(ap_rst_n_inv),
    .n(scalar_n)
);
  
fifo
#(
  .DATA_WIDTH(64 - 0 + 1),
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
  .DATA_WIDTH(64 - 0 + 1),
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
  .DATA_WIDTH(128 - 0 + 1),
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
  
fifo
#(
  .DATA_WIDTH(32 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
f_0
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(f_0__dout),
  .if_empty_n(f_0__empty_n),
  .if_read(f_0__read),
  .if_read_ce(1'b1),
  .if_din(f_0__din),
  .if_full_n(f_0__full_n),
  .if_write(f_0__write),
  .if_write_ce(1'b1)
);
  
fifo
#(
  .DATA_WIDTH(16 - 0 + 1),
  .ADDR_WIDTH(1),
  .DEPTH(2)
)
e_tail
(
  .clk(ap_clk),
  .reset(~ap_rst_n),
  .if_dout(e_tail__dout),
  .if_empty_n(e_tail__empty_n),
  .if_read(e_tail__read),
  .if_read_ce(1'b1),
  .if_din(e_tail__din),
  .if_full_n(e_tail__full_n),
  .if_write(e_tail__write),
  .if_write_ce(1'b1)
);
  
load
load_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(load_0__ap_start),
  .ap_done(load_0__ap_done),
  .ap_idle(load_0__ap_idle),
  .ap_ready(load_0__ap_ready),
  .m_axi_src_ARADDR(m_axi_src_ARADDR),
  .out0_s_din(a__din),
  .out0_s_full_n(a__full_n),
  .out0_s_write(a__write),
  .out1_s_din(b__din),
  .out1_s_full_n(b__full_n),
  .out1_s_write(b__write)
);
  
scale
scale_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(scale_0__ap_start),
  .ap_done(scale_0__ap_done),
  .ap_idle(scale_0__ap_idle),
  .ap_ready(scale_0__ap_ready),
  .n(scale_0___n__q0),
  .in_s_dout(a__dout),
  .in_s_empty_n(a__empty_n),
  .in_s_read(a__read),
  .out_s_din(c__din),
  .out_s_full_n(c__full_n),
  .out_s_write(c__write)
);
  
scale
scale_1
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(scale_1__ap_start),
  .ap_done(scale_1__ap_done),
  .ap_idle(scale_1__ap_idle),
  .ap_ready(scale_1__ap_ready),
  .n(scale_1___n__q0),
  .in_s_dout(b__dout),
  .in_s_empty_n(b__empty_n),
  .in_s_read(b__read),
  .out_s_din(d__din),
  .out_s_full_n(d__full_n),
  .out_s_write(d__write)
);
  
mix
mix_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(mix_0__ap_start),
  .ap_done(mix_0__ap_done),
  .ap_idle(mix_0__ap_idle),
  .ap_ready(mix_0__ap_ready),
  .n(mix_0___n__q0),
  .base(mix_0___base__q0),
  .tbl_read_addr_din(tbl_read_addr__din),
  .in0_s_dout(c__dout),
  .in0_s_empty_n(c__empty_n),
  .in0_s_read(c__read),
  .in1_s_dout(d__dout),
  .in1_s_empty_n(d__empty_n),
  .in1_s_read(d__read),
  .out_s_din(e__din),
  .out_s_full_n(e__full_n),
  .out_s_write(e__write),
  .out1_s_din(f_0__din),
  .out1_s_full_n(f_0__full_n),
  .out1_s_write(f_0__write)
);
  
x_store
x_store_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(x_store_0__ap_start),
  .ap_done(x_store_0__ap_done),
  .ap_idle(x_store_0__ap_idle),
  .ap_ready(x_store_0__ap_ready),
  .n(x_store_0___n__q0),
  .in0_s_dout(f_0__dout),
  .in0_s_empty_n(f_0__empty_n),
  .in0_s_read(f_0__read),
  .in1_s_dout(e_tail__dout),
  .in1_s_empty_n(e_tail__empty_n),
  .in1_s_read(e_tail__read)
);
  
store
store_0
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(store_0__ap_start),
  .ap_done(store_0__ap_done),
  .ap_idle(store_0__ap_idle),
  .ap_ready(store_0__ap_ready),
  .n(store_0___n__q0),
  .m_axi_dst_ARADDR(m_axi_dst_ARADDR),
  .in_s_dout(e__dout),
  .in_s_empty_n(e__empty_n),
  .in_s_read(e__read),
  .out_s_din(e_tail__din),
  .out_s_full_n(e_tail__full_n),
  .out_s_write(e_tail__write)
);
  
async_mmap
#(
  .DataWidth(64),
  .AddrWidth(64)
)
tbl__m_axi
(
  .clk(ap_clk),
  .rst(~ap_rst_n),
  .read_addr_din(tbl_read_addr__din),
  .m_axi_ARADDR(m_axi_tbl_ARADDR)
);
  
axi_crossbar_2x1
#(
  .DATA_WIDTH(64)
)
axi_crossbar_2x1__src
(
  .clk(ap_clk),
  .rst(ap_rst_n_inv),
  .s_araddr(m_axi_src_xbar_ARADDR),
  .m_araddr(m_axi_src_ARADDR)
);
  
toy_kernel_fsm
__tapa_fsm_unit
(
  .ap_clk(ap_clk),
  .ap_rst_n(ap_rst_n),
  .ap_start(ap_start),
  .ap_done(ap_done),
  .ap_idle(ap_idle),
  .ap_ready(ap_ready),
  .n(scalar_n),
  .base(base),
  .load_0__ap_start(load_0__ap_start),
  .load_0__ap_ready(load_0__ap_ready),
  .load_0__ap_done(load_0__ap_done),
  .load_0__ap_idle(load_0__ap_idle),
  .scale_0__ap_start(scale_0__ap_start),
  .scale_0__ap_ready(scale_0__ap_ready),
  .scale_0__ap_done(scale_0__ap_done),
  .scale_0__ap_idle(scale_0__ap_idle),
  .scale_0___n__q0(scale_0___n__q0),
  .scale_1__ap_start(scale_1__ap_start),
  .scale_1__ap_ready(scale_1__ap_ready),
  .scale_1__ap_done(scale_1__ap_done),
  .scale_1__ap_idle(scale_1__ap_idle),
  .scale_1___n__q0(scale_1___n__q0),
  .mix_0__ap_start(mix_0__ap_start),
  .mix_0__ap_ready(mix_0__ap_ready),
  .mix_0__ap_done(mix_0__ap_done),
  .mix_0__ap_idle(mix_0__ap_idle),
  .mix_0___n__q0(mix_0___n__q0),
  .mix_0___base__q0(mix_0___base__q0),
  .x_store_0__ap_start(x_store_0__ap_start),
  .x_store_0__ap_ready(x_store_0__ap_ready),
  .x_store_0__ap_done(x_store_0__ap_done),
  .x_store_0__ap_idle(x_store_0__ap_idle),
  .x_store_0___n__q0(x_store_0___n__q0),
  .store_0__ap_start(store_0__ap_start),
  .store_0__ap_ready(store_0__ap_ready),
  .store_0__ap_done(store_0__ap_done),
  .store_0__ap_idle(store_0__ap_idle),
  .store_0___n__q0(store_0___n__q0),
  .m_axi_dst_ARADDR(m_axi_dst_ARADDR)
);

endmodule
