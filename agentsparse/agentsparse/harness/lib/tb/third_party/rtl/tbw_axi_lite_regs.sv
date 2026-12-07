// Test fixture: the vendored PULP `axi_lite_regs` (NB bytes of registers behind AXI-Lite)
// with flat AXI-Lite ports (s_axil) and the register vectors as flat ports.
`include "axi/typedef.svh"
module tbw_axi_lite_regs #(
    parameter int unsigned AW = 32,
    parameter int unsigned DW = 32,
    parameter int unsigned NB = 8,
    parameter logic [NB-1:0] RO = '0
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic [  AW-1:0] s_axil_awaddr,
    input  logic [     2:0] s_axil_awprot,
    input  logic            s_axil_awvalid,
    output logic            s_axil_awready,
    input  logic [  DW-1:0] s_axil_wdata,
    input  logic [DW/8-1:0] s_axil_wstrb,
    input  logic            s_axil_wvalid,
    output logic            s_axil_wready,
    output logic [     1:0] s_axil_bresp,
    output logic            s_axil_bvalid,
    input  logic            s_axil_bready,
    input  logic [  AW-1:0] s_axil_araddr,
    input  logic [     2:0] s_axil_arprot,
    input  logic            s_axil_arvalid,
    output logic            s_axil_arready,
    output logic [  DW-1:0] s_axil_rdata,
    output logic [     1:0] s_axil_rresp,
    output logic            s_axil_rvalid,
    input  logic            s_axil_rready,
    output logic [  NB-1:0] wr_active,
    output logic [  NB-1:0] rd_active,
    input  logic [NB*8-1:0] reg_d,
    input  logic [  NB-1:0] reg_load,
    output logic [NB*8-1:0] reg_q
);
  typedef logic [AW-1:0] addr_t;
  typedef logic [DW-1:0] data_t;
  typedef logic [DW/8-1:0] strb_t;
  `AXI_LITE_TYPEDEF_ALL(axil, addr_t, data_t, strb_t)
  axil_req_t req;
  axil_resp_t rsp;
  always_comb begin
    req = '0;
    req.aw.addr = s_axil_awaddr;
    req.aw.prot = s_axil_awprot;
    req.aw_valid = s_axil_awvalid;
    req.w.data = s_axil_wdata;
    req.w.strb = s_axil_wstrb;
    req.w_valid = s_axil_wvalid;
    req.b_ready = s_axil_bready;
    req.ar.addr = s_axil_araddr;
    req.ar.prot = s_axil_arprot;
    req.ar_valid = s_axil_arvalid;
    req.r_ready = s_axil_rready;
  end
  assign s_axil_awready = rsp.aw_ready;
  assign s_axil_wready  = rsp.w_ready;
  assign s_axil_bresp   = rsp.b.resp;
  assign s_axil_bvalid  = rsp.b_valid;
  assign s_axil_arready = rsp.ar_ready;
  assign s_axil_rdata   = rsp.r.data;
  assign s_axil_rresp   = rsp.r.resp;
  assign s_axil_rvalid  = rsp.r_valid;
  axi_lite_regs #(
      .RegNumBytes(NB),
      .AxiAddrWidth(AW),
      .AxiDataWidth(DW),
      .AxiReadOnly(RO),
      .req_lite_t(axil_req_t),
      .resp_lite_t(axil_resp_t)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .axi_req_i(req),
      .axi_resp_o(rsp),
      .wr_active_o(wr_active),
      .rd_active_o(rd_active),
      .reg_d_i(reg_d),
      .reg_load_i(reg_load),
      .reg_q_o(reg_q)
  );
endmodule
