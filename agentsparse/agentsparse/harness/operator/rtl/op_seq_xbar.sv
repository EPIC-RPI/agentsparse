// Module:     op_seq_xbar
// Function:   The kernel's register bus with the sequencer: two AXI-Lite masters (the
//             host through its gate, s0; the sequencer, s1) and two slaves (the shell's
//             registers, m0; the sequencer's window 0xE00..0xEFF, m1) through the vendored
//             PULP axi_lite_xbar, its ports in flat form; the address decides the slave.
// Golden:     model/seq.py::route
// Latency:    axi_lite_xbar without spill registers (NO_LATENCY): its demux and mux
//             hold one transaction per master; a request reaches its slave in the cycle
//             it is offered once granted
// Interfaces: aw s0 [stream]: s0_awvalid, s0_awready, s0_awaddr;
//             w s0 [stream]: s0_wvalid, s0_wready, s0_wdata, s0_wstrb;
//             b s0 [stream]: s0_bvalid, s0_bready, s0_bresp;
//             ar s0 [stream]: s0_arvalid, s0_arready, s0_araddr;
//             r s0 [stream]: s0_rvalid, s0_rready, s0_rdata, s0_rresp;
//             aw s1 [stream]: s1_awvalid, s1_awready, s1_awaddr;
//             w s1 [stream]: s1_wvalid, s1_wready, s1_wdata, s1_wstrb;
//             b s1 [stream]: s1_bvalid, s1_bready, s1_bresp;
//             ar s1 [stream]: s1_arvalid, s1_arready, s1_araddr;
//             r s1 [stream]: s1_rvalid, s1_rready, s1_rdata, s1_rresp;
//             aw m0 [stream]: m0_awvalid, m0_awready, m0_awaddr;
//             w m0 [stream]: m0_wvalid, m0_wready, m0_wdata, m0_wstrb;
//             b m0 [stream]: m0_bvalid, m0_bready, m0_bresp;
//             ar m0 [stream]: m0_arvalid, m0_arready, m0_araddr;
//             r m0 [stream]: m0_rvalid, m0_rready, m0_rdata, m0_rresp;
//             aw m1 [stream]: m1_awvalid, m1_awready, m1_awaddr;
//             w m1 [stream]: m1_wvalid, m1_wready, m1_wdata, m1_wstrb;
//             b m1 [stream]: m1_bvalid, m1_bready, m1_bresp;
//             ar m1 [stream]: m1_arvalid, m1_arready, m1_araddr;
//             r m1 [stream]: m1_rvalid, m1_rready, m1_rdata, m1_rresp;
//             cell reset [level]: rst_ni (registered: the shell's reset register)
// Parameters: AXIL_ADDR_W, AXIL_DATA_W, AXIL_STRB_W, AXI_RESP_W
`include "mp_params.svh"
`include "axi/typedef.svh"

module op_seq_xbar (
    input logic clk,
    input logic rst_n,
    input logic rst_ni,

    input  logic                       s0_awvalid,
    output logic                       s0_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s0_awaddr,
    input  logic                       s0_wvalid,
    output logic                       s0_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s0_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] s0_wstrb,
    output logic                       s0_bvalid,
    input  logic                       s0_bready,
    output logic [ `MP_AXI_RESP_W-1:0] s0_bresp,
    input  logic                       s0_arvalid,
    output logic                       s0_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s0_araddr,
    output logic                       s0_rvalid,
    input  logic                       s0_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s0_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s0_rresp,

    input  logic                       s1_awvalid,
    output logic                       s1_awready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s1_awaddr,
    input  logic                       s1_wvalid,
    output logic                       s1_wready,
    input  logic [`MP_AXIL_DATA_W-1:0] s1_wdata,
    input  logic [`MP_AXIL_STRB_W-1:0] s1_wstrb,
    output logic                       s1_bvalid,
    input  logic                       s1_bready,
    output logic [ `MP_AXI_RESP_W-1:0] s1_bresp,
    input  logic                       s1_arvalid,
    output logic                       s1_arready,
    input  logic [`MP_AXIL_ADDR_W-1:0] s1_araddr,
    output logic                       s1_rvalid,
    input  logic                       s1_rready,
    output logic [`MP_AXIL_DATA_W-1:0] s1_rdata,
    output logic [ `MP_AXI_RESP_W-1:0] s1_rresp,

    output logic                       m0_awvalid,
    input  logic                       m0_awready,
    output logic [`MP_AXIL_ADDR_W-1:0] m0_awaddr,
    output logic                       m0_wvalid,
    input  logic                       m0_wready,
    output logic [`MP_AXIL_DATA_W-1:0] m0_wdata,
    output logic [`MP_AXIL_STRB_W-1:0] m0_wstrb,
    input  logic                       m0_bvalid,
    output logic                       m0_bready,
    input  logic [ `MP_AXI_RESP_W-1:0] m0_bresp,
    output logic                       m0_arvalid,
    input  logic                       m0_arready,
    output logic [`MP_AXIL_ADDR_W-1:0] m0_araddr,
    input  logic                       m0_rvalid,
    output logic                       m0_rready,
    input  logic [`MP_AXIL_DATA_W-1:0] m0_rdata,
    input  logic [ `MP_AXI_RESP_W-1:0] m0_rresp,

    output logic                       m1_awvalid,
    input  logic                       m1_awready,
    output logic [`MP_AXIL_ADDR_W-1:0] m1_awaddr,
    output logic                       m1_wvalid,
    input  logic                       m1_wready,
    output logic [`MP_AXIL_DATA_W-1:0] m1_wdata,
    output logic [`MP_AXIL_STRB_W-1:0] m1_wstrb,
    input  logic                       m1_bvalid,
    output logic                       m1_bready,
    input  logic [ `MP_AXI_RESP_W-1:0] m1_bresp,
    output logic                       m1_arvalid,
    input  logic                       m1_arready,
    output logic [`MP_AXIL_ADDR_W-1:0] m1_araddr,
    input  logic                       m1_rvalid,
    output logic                       m1_rready,
    input  logic [`MP_AXIL_DATA_W-1:0] m1_rdata,
    input  logic [ `MP_AXI_RESP_W-1:0] m1_rresp
);

  localparam int unsigned AW = `MP_AXIL_ADDR_W;  // register offset bits
  localparam int unsigned DW = `MP_AXIL_DATA_W;  // register word bits
  localparam int unsigned N_PORTS = 2;  // masters and slaves of the crossbar
  // the sequencer's window (model/seq.py SEQ_BASE, SEQ_END): slave 1; the rest: slave 0
  localparam logic [AW-1:0] SEQ_BASE = 'hE00, SEQ_END = 'hF00;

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
      NoSlvPorts: N_PORTS,
      NoMstPorts: N_PORTS,
      MaxMstTrans: 1,  // each master has one transaction in flight (op_seq_bus, the host)
      MaxSlvTrans: 1,
      FallThrough: 1'b0,
      LatencyMode: axi_pkg::NO_LATENCY,
      PipelineStages: 0,
      AxiIdWidthSlvPorts: 1,
      AxiIdUsedSlvPorts: 0,
      UniqueIds: 1'b0,
      AxiAddrWidth: AW,
      AxiDataWidth: DW,
      NoAddrRules: 1
  };
  localparam rule_t [0:0] MAP = '{'{idx: 1, start_addr: SEQ_BASE, end_addr: SEQ_END}};

  axil_req_t [N_PORTS-1:0] slv_req, mst_req;
  axil_resp_t [N_PORTS-1:0] slv_rsp, mst_rsp;

  always_comb begin
    slv_req = '0;
    slv_req[0].aw = '{addr: s0_awaddr, prot: '0};
    slv_req[0].aw_valid = s0_awvalid;
    slv_req[0].w = '{data: s0_wdata, strb: s0_wstrb};
    slv_req[0].w_valid = s0_wvalid;
    slv_req[0].b_ready = s0_bready;
    slv_req[0].ar = '{addr: s0_araddr, prot: '0};
    slv_req[0].ar_valid = s0_arvalid;
    slv_req[0].r_ready = s0_rready;
    slv_req[1].aw = '{addr: s1_awaddr, prot: '0};
    slv_req[1].aw_valid = s1_awvalid;
    slv_req[1].w = '{data: s1_wdata, strb: s1_wstrb};
    slv_req[1].w_valid = s1_wvalid;
    slv_req[1].b_ready = s1_bready;
    slv_req[1].ar = '{addr: s1_araddr, prot: '0};
    slv_req[1].ar_valid = s1_arvalid;
    slv_req[1].r_ready = s1_rready;
    mst_rsp[0] = '{
        aw_ready: m0_awready,
        w_ready: m0_wready,
        b: '{resp: m0_bresp},
        b_valid: m0_bvalid,
        ar_ready: m0_arready,
        r: '{data: m0_rdata, resp: m0_rresp},
        r_valid: m0_rvalid
    };
    mst_rsp[1] = '{
        aw_ready: m1_awready,
        w_ready: m1_wready,
        b: '{resp: m1_bresp},
        b_valid: m1_bvalid,
        ar_ready: m1_arready,
        r: '{data: m1_rdata, resp: m1_rresp},
        r_valid: m1_rvalid
    };
  end

  axi_lite_xbar #(
      .Cfg       (Cfg),
      .aw_chan_t (axil_aw_chan_t),
      .w_chan_t  (axil_w_chan_t),
      .b_chan_t  (axil_b_chan_t),
      .ar_chan_t (axil_ar_chan_t),
      .r_chan_t  (axil_r_chan_t),
      .axi_req_t (axil_req_t),
      .axi_resp_t(axil_resp_t),
      .rule_t    (rule_t)
  ) u_xbar (
      .clk_i                (clk),
      .rst_ni,
      .test_i               (1'b0),
      .slv_ports_req_i      (slv_req),
      .slv_ports_resp_o     (slv_rsp),
      .mst_ports_req_o      (mst_req),
      .mst_ports_resp_i     (mst_rsp),
      .addr_map_i           (MAP),
      .en_default_mst_port_i(2'b11),    // any other address: the shell (it answers all)
      .default_mst_port_i   ('0)
  );

  assign s0_awready = slv_rsp[0].aw_ready;
  assign s0_wready  = slv_rsp[0].w_ready;
  assign s0_bvalid  = slv_rsp[0].b_valid;
  assign s0_bresp   = slv_rsp[0].b.resp;
  assign s0_arready = slv_rsp[0].ar_ready;
  assign s0_rvalid  = slv_rsp[0].r_valid;
  assign s0_rdata   = slv_rsp[0].r.data;
  assign s0_rresp   = slv_rsp[0].r.resp;
  assign s1_awready = slv_rsp[1].aw_ready;
  assign s1_wready  = slv_rsp[1].w_ready;
  assign s1_bvalid  = slv_rsp[1].b_valid;
  assign s1_bresp   = slv_rsp[1].b.resp;
  assign s1_arready = slv_rsp[1].ar_ready;
  assign s1_rvalid  = slv_rsp[1].r_valid;
  assign s1_rdata   = slv_rsp[1].r.data;
  assign s1_rresp   = slv_rsp[1].r.resp;

  assign m0_awvalid = mst_req[0].aw_valid;
  assign m0_awaddr  = mst_req[0].aw.addr;
  assign m0_wvalid  = mst_req[0].w_valid;
  assign m0_wdata   = mst_req[0].w.data;
  assign m0_wstrb   = mst_req[0].w.strb;
  assign m0_bready  = mst_req[0].b_ready;
  assign m0_arvalid = mst_req[0].ar_valid;
  assign m0_araddr  = mst_req[0].ar.addr;
  assign m0_rready  = mst_req[0].r_ready;
  assign m1_awvalid = mst_req[1].aw_valid;
  assign m1_awaddr  = mst_req[1].aw.addr;
  assign m1_wvalid  = mst_req[1].w_valid;
  assign m1_wdata   = mst_req[1].w.data;
  assign m1_wstrb   = mst_req[1].w.strb;
  assign m1_bready  = mst_req[1].b_ready;
  assign m1_arvalid = mst_req[1].ar_valid;
  assign m1_araddr  = mst_req[1].ar.addr;
  assign m1_rready  = mst_req[1].r_ready;

  logic unused;
  assign unused = &{1'b0, rst_n, mst_req[0].aw.prot, mst_req[0].ar.prot, mst_req[1].aw.prot,
                    mst_req[1].ar.prot};

endmodule : op_seq_xbar
