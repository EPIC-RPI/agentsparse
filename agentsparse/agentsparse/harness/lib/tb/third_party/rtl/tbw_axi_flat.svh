// Test fixture (not a library module): flat AXI4 ports, named as cocotbext-axi expects
// (<p>_awaddr, ...), connected to the request/response structs of the vendored PULP axi
// cells (axi/typedef.svh). ATOP and user fields are driven to zero.
`ifndef TBW_AXI_FLAT_SVH
`define TBW_AXI_FLAT_SVH

// Ports of a slave-side bus (the cocotb master drives it).
`define TBW_AXI_S_PORTS(p, AW, DW, IW) \
  input  logic [IW-1:0] p``_awid, input logic [AW-1:0] p``_awaddr, input logic [7:0] p``_awlen, \
  input  logic [2:0] p``_awsize, input logic [1:0] p``_awburst, input logic p``_awlock, \
  input  logic [3:0] p``_awcache, input logic [2:0] p``_awprot, input logic [3:0] p``_awqos, \
  input  logic p``_awvalid, output logic p``_awready, \
  input  logic [DW-1:0] p``_wdata, input logic [DW/8-1:0] p``_wstrb, input logic p``_wlast, \
  input  logic p``_wvalid, output logic p``_wready, \
  output logic [IW-1:0] p``_bid, output logic [1:0] p``_bresp, output logic p``_bvalid, \
  input  logic p``_bready, \
  input  logic [IW-1:0] p``_arid, input logic [AW-1:0] p``_araddr, input logic [7:0] p``_arlen, \
  input  logic [2:0] p``_arsize, input logic [1:0] p``_arburst, input logic p``_arlock, \
  input  logic [3:0] p``_arcache, input logic [2:0] p``_arprot, input logic [3:0] p``_arqos, \
  input  logic p``_arvalid, output logic p``_arready, \
  output logic [IW-1:0] p``_rid, output logic [DW-1:0] p``_rdata, output logic [1:0] p``_rresp, \
  output logic p``_rlast, output logic p``_rvalid, input logic p``_rready

// Ports of a master-side bus (a cocotb memory model answers it).
`define TBW_AXI_M_PORTS(p, AW, DW, IW) \
  output logic [IW-1:0] p``_awid, output logic [AW-1:0] p``_awaddr, output logic [7:0] p``_awlen, \
  output logic [2:0] p``_awsize, output logic [1:0] p``_awburst, output logic p``_awlock, \
  output logic [3:0] p``_awcache, output logic [2:0] p``_awprot, output logic [3:0] p``_awqos, \
  output logic p``_awvalid, input logic p``_awready, \
  output logic [DW-1:0] p``_wdata, output logic [DW/8-1:0] p``_wstrb, output logic p``_wlast, \
  output logic p``_wvalid, input logic p``_wready, \
  input  logic [IW-1:0] p``_bid, input logic [1:0] p``_bresp, input logic p``_bvalid, \
  output logic p``_bready, \
  output logic [IW-1:0] p``_arid, output logic [AW-1:0] p``_araddr, output logic [7:0] p``_arlen, \
  output logic [2:0] p``_arsize, output logic [1:0] p``_arburst, output logic p``_arlock, \
  output logic [3:0] p``_arcache, output logic [2:0] p``_arprot, output logic [3:0] p``_arqos, \
  output logic p``_arvalid, input logic p``_arready, \
  input  logic [IW-1:0] p``_rid, input logic [DW-1:0] p``_rdata, input logic [1:0] p``_rresp, \
  input  logic p``_rlast, input logic p``_rvalid, output logic p``_rready

// Slave-side flat ports -> req struct, rsp struct -> flat ports.
`define TBW_AXI_S_CONNECT(p, req, rsp) \
  always_comb begin \
    req = '0; \
    req.aw.id = p``_awid; req.aw.addr = p``_awaddr; req.aw.len = p``_awlen; \
    req.aw.size = p``_awsize; req.aw.burst = p``_awburst; req.aw.lock = p``_awlock; \
    req.aw.cache = p``_awcache; req.aw.prot = p``_awprot; req.aw.qos = p``_awqos; \
    req.aw_valid = p``_awvalid; \
    req.w.data = p``_wdata; req.w.strb = p``_wstrb; req.w.last = p``_wlast; \
    req.w_valid = p``_wvalid; req.b_ready = p``_bready; \
    req.ar.id = p``_arid; req.ar.addr = p``_araddr; req.ar.len = p``_arlen; \
    req.ar.size = p``_arsize; req.ar.burst = p``_arburst; req.ar.lock = p``_arlock; \
    req.ar.cache = p``_arcache; req.ar.prot = p``_arprot; req.ar.qos = p``_arqos; \
    req.ar_valid = p``_arvalid; req.r_ready = p``_rready; \
  end \
  assign p``_awready = rsp.aw_ready; assign p``_wready = rsp.w_ready; \
  assign p``_bid = rsp.b.id; assign p``_bresp = rsp.b.resp; assign p``_bvalid = rsp.b_valid; \
  assign p``_arready = rsp.ar_ready; \
  assign p``_rid = rsp.r.id; assign p``_rdata = rsp.r.data; assign p``_rresp = rsp.r.resp; \
  assign p``_rlast = rsp.r.last; assign p``_rvalid = rsp.r_valid;

// req struct -> master-side flat ports, flat ports -> rsp struct.
`define TBW_AXI_M_CONNECT(p, req, rsp) \
  assign p``_awid = req.aw.id; assign p``_awaddr = req.aw.addr; assign p``_awlen = req.aw.len; \
  assign p``_awsize = req.aw.size; assign p``_awburst = req.aw.burst; \
  assign p``_awlock = req.aw.lock; assign p``_awcache = req.aw.cache; \
  assign p``_awprot = req.aw.prot; assign p``_awqos = req.aw.qos; \
  assign p``_awvalid = req.aw_valid; \
  assign p``_wdata = req.w.data; assign p``_wstrb = req.w.strb; assign p``_wlast = req.w.last; \
  assign p``_wvalid = req.w_valid; assign p``_bready = req.b_ready; \
  assign p``_arid = req.ar.id; assign p``_araddr = req.ar.addr; assign p``_arlen = req.ar.len; \
  assign p``_arsize = req.ar.size; assign p``_arburst = req.ar.burst; \
  assign p``_arlock = req.ar.lock; assign p``_arcache = req.ar.cache; \
  assign p``_arprot = req.ar.prot; assign p``_arqos = req.ar.qos; \
  assign p``_arvalid = req.ar_valid; assign p``_rready = req.r_ready; \
  always_comb begin \
    rsp = '0; \
    rsp.aw_ready = p``_awready; rsp.w_ready = p``_wready; \
    rsp.b.id = p``_bid; rsp.b.resp = p``_bresp; rsp.b_valid = p``_bvalid; \
    rsp.ar_ready = p``_arready; \
    rsp.r.id = p``_rid; rsp.r.data = p``_rdata; rsp.r.resp = p``_rresp; \
    rsp.r.last = p``_rlast; rsp.r_valid = p``_rvalid; \
  end

`endif
