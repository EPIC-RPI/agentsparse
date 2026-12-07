// Test fixture: the vendored PULP `axi_lite_xbar` with two masters (s0, s1) and two
// slaves (m0, m1) in flat AXI-Lite ports; addresses in [BASE, LIMIT) go to m1, every
// other address to m0 (the default port). CUT = 0 with MAX_TRANS = 1 is the operator
// kernel's configuration (harness/operator/rtl/op_seq_xbar.sv: NO_LATENCY, one
// transaction in flight per port); CUT = 1 puts a spill register on every AW/AR channel.
`include "axi/typedef.svh"
module tbw_axi_lite_xbar #(
    parameter int unsigned AW = 12,
    parameter int unsigned DW = 32,
    parameter logic [AW-1:0] BASE = 'hE00,
    parameter logic [AW-1:0] LIMIT = 'hF00,
    parameter bit CUT = 1'b1,  // 1: LatencyMode CUT_ALL_AX; 0: NO_LATENCY
    parameter int unsigned MAX_TRANS = 4  // MaxMstTrans and MaxSlvTrans
) (
    input  logic clk,
    input  logic rst_n,
    input  logic [AW-1:0] s0_awaddr,
    input  logic [2:0] s0_awprot,
    input  logic s0_awvalid,
    output logic s0_awready,
    input  logic [DW-1:0] s0_wdata,
    input  logic [DW/8-1:0] s0_wstrb,
    input  logic s0_wvalid,
    output logic s0_wready,
    output logic [1:0] s0_bresp,
    output logic s0_bvalid,
    input  logic s0_bready,
    input  logic [AW-1:0] s0_araddr,
    input  logic [2:0] s0_arprot,
    input  logic s0_arvalid,
    output logic s0_arready,
    output logic [DW-1:0] s0_rdata,
    output logic [1:0] s0_rresp,
    output logic s0_rvalid,
    input  logic s0_rready,
    input  logic [AW-1:0] s1_awaddr,
    input  logic [2:0] s1_awprot,
    input  logic s1_awvalid,
    output logic s1_awready,
    input  logic [DW-1:0] s1_wdata,
    input  logic [DW/8-1:0] s1_wstrb,
    input  logic s1_wvalid,
    output logic s1_wready,
    output logic [1:0] s1_bresp,
    output logic s1_bvalid,
    input  logic s1_bready,
    input  logic [AW-1:0] s1_araddr,
    input  logic [2:0] s1_arprot,
    input  logic s1_arvalid,
    output logic s1_arready,
    output logic [DW-1:0] s1_rdata,
    output logic [1:0] s1_rresp,
    output logic s1_rvalid,
    input  logic s1_rready,
    output logic [AW-1:0] m0_awaddr,
    output logic [2:0] m0_awprot,
    output logic m0_awvalid,
    input  logic m0_awready,
    output logic [DW-1:0] m0_wdata,
    output logic [DW/8-1:0] m0_wstrb,
    output logic m0_wvalid,
    input  logic m0_wready,
    input  logic [1:0] m0_bresp,
    input  logic m0_bvalid,
    output logic m0_bready,
    output logic [AW-1:0] m0_araddr,
    output logic [2:0] m0_arprot,
    output logic m0_arvalid,
    input  logic m0_arready,
    input  logic [DW-1:0] m0_rdata,
    input  logic [1:0] m0_rresp,
    input  logic m0_rvalid,
    output logic m0_rready,
    output logic [AW-1:0] m1_awaddr,
    output logic [2:0] m1_awprot,
    output logic m1_awvalid,
    input  logic m1_awready,
    output logic [DW-1:0] m1_wdata,
    output logic [DW/8-1:0] m1_wstrb,
    output logic m1_wvalid,
    input  logic m1_wready,
    input  logic [1:0] m1_bresp,
    input  logic m1_bvalid,
    output logic m1_bready,
    output logic [AW-1:0] m1_araddr,
    output logic [2:0] m1_arprot,
    output logic m1_arvalid,
    input  logic m1_arready,
    input  logic [DW-1:0] m1_rdata,
    input  logic [1:0] m1_rresp,
    input  logic m1_rvalid,
    output logic m1_rready
);
  typedef logic [AW-1:0] addr_t;
  typedef logic [DW-1:0] data_t;
  typedef logic [DW/8-1:0] strb_t;
  `AXI_LITE_TYPEDEF_ALL(axil, addr_t, data_t, strb_t)
  typedef struct packed {
    int unsigned idx;
    addr_t start_addr;
    addr_t end_addr;
  } rule_t;
  localparam axi_pkg::xbar_cfg_t Cfg = '{
      NoSlvPorts: 2, NoMstPorts: 2, MaxMstTrans: MAX_TRANS, MaxSlvTrans: MAX_TRANS,
      FallThrough: 1'b0, LatencyMode: CUT ? axi_pkg::CUT_ALL_AX : axi_pkg::NO_LATENCY,
      PipelineStages: 0, AxiIdWidthSlvPorts: 1,
      AxiIdUsedSlvPorts: 0, UniqueIds: 1'b0, AxiAddrWidth: AW, AxiDataWidth: DW,
      NoAddrRules: 1};
  localparam rule_t [0:0] MAP = '{'{idx: 1, start_addr: BASE, end_addr: LIMIT}};
  axil_req_t [1:0] req, mreq;
  axil_resp_t [1:0] rsp, mrsp;
  always_comb begin
    req = '0;
    req[0].aw = '{addr: s0_awaddr, prot: s0_awprot};
    req[0].aw_valid = s0_awvalid;
    req[0].w = '{data: s0_wdata, strb: s0_wstrb};
    req[0].w_valid = s0_wvalid;
    req[0].b_ready = s0_bready;
    req[0].ar = '{addr: s0_araddr, prot: s0_arprot};
    req[0].ar_valid = s0_arvalid;
    req[0].r_ready = s0_rready;
    mrsp[0] = '{aw_ready: m0_awready, w_ready: m0_wready, b: '{resp: m0_bresp},
                 b_valid: m0_bvalid, ar_ready: m0_arready,
                 r: '{data: m0_rdata, resp: m0_rresp}, r_valid: m0_rvalid};
    req[1].aw = '{addr: s1_awaddr, prot: s1_awprot};
    req[1].aw_valid = s1_awvalid;
    req[1].w = '{data: s1_wdata, strb: s1_wstrb};
    req[1].w_valid = s1_wvalid;
    req[1].b_ready = s1_bready;
    req[1].ar = '{addr: s1_araddr, prot: s1_arprot};
    req[1].ar_valid = s1_arvalid;
    req[1].r_ready = s1_rready;
    mrsp[1] = '{aw_ready: m1_awready, w_ready: m1_wready, b: '{resp: m1_bresp},
                 b_valid: m1_bvalid, ar_ready: m1_arready,
                 r: '{data: m1_rdata, resp: m1_rresp}, r_valid: m1_rvalid};
  end
  axi_lite_xbar #(
      .Cfg(Cfg),
      .aw_chan_t(axil_aw_chan_t),
      .w_chan_t(axil_w_chan_t),
      .b_chan_t(axil_b_chan_t),
      .ar_chan_t(axil_ar_chan_t),
      .r_chan_t(axil_r_chan_t),
      .axi_req_t(axil_req_t),
      .axi_resp_t(axil_resp_t),
      .rule_t(rule_t)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .test_i(1'b0),
      .slv_ports_req_i(req),
      .slv_ports_resp_o(rsp),
      .mst_ports_req_o(mreq),
      .mst_ports_resp_i(mrsp),
      .addr_map_i(MAP),
      .en_default_mst_port_i(2'b11),
      .default_mst_port_i('0)
  );
  assign s0_awready = rsp[0].aw_ready;
  assign s0_wready = rsp[0].w_ready;
  assign s0_bresp = rsp[0].b.resp;
  assign s0_bvalid = rsp[0].b_valid;
  assign s0_arready = rsp[0].ar_ready;
  assign s0_rdata = rsp[0].r.data;
  assign s0_rresp = rsp[0].r.resp;
  assign s0_rvalid = rsp[0].r_valid;
  assign m0_awaddr = mreq[0].aw.addr;
  assign m0_awprot = mreq[0].aw.prot;
  assign m0_awvalid = mreq[0].aw_valid;
  assign m0_wdata = mreq[0].w.data;
  assign m0_wstrb = mreq[0].w.strb;
  assign m0_wvalid = mreq[0].w_valid;
  assign m0_bready = mreq[0].b_ready;
  assign m0_araddr = mreq[0].ar.addr;
  assign m0_arprot = mreq[0].ar.prot;
  assign m0_arvalid = mreq[0].ar_valid;
  assign m0_rready = mreq[0].r_ready;
  assign s1_awready = rsp[1].aw_ready;
  assign s1_wready = rsp[1].w_ready;
  assign s1_bresp = rsp[1].b.resp;
  assign s1_bvalid = rsp[1].b_valid;
  assign s1_arready = rsp[1].ar_ready;
  assign s1_rdata = rsp[1].r.data;
  assign s1_rresp = rsp[1].r.resp;
  assign s1_rvalid = rsp[1].r_valid;
  assign m1_awaddr = mreq[1].aw.addr;
  assign m1_awprot = mreq[1].aw.prot;
  assign m1_awvalid = mreq[1].aw_valid;
  assign m1_wdata = mreq[1].w.data;
  assign m1_wstrb = mreq[1].w.strb;
  assign m1_wvalid = mreq[1].w_valid;
  assign m1_bready = mreq[1].b_ready;
  assign m1_araddr = mreq[1].ar.addr;
  assign m1_arprot = mreq[1].ar.prot;
  assign m1_arvalid = mreq[1].ar_valid;
  assign m1_rready = mreq[1].r_ready;
endmodule
