// Test fixture: the vendored PULP `axi_dw_converter` from an SDW-bit slave port (s_axi) to
// an MDW-bit master port (m_axi); SDW < MDW upsizes, SDW > MDW downsizes.
`include "axi/typedef.svh"
`include "tbw_axi_flat.svh"
module tbw_axi_dw_converter #(
    parameter int unsigned AW = 32,
    parameter int unsigned SDW = 64,
    parameter int unsigned MDW = 256,
    parameter int unsigned IW = 4,
    parameter int unsigned READS = 4
) (
    input logic clk,
    input logic rst_n,
    `TBW_AXI_S_PORTS(s_axi, AW, SDW, IW),
    `TBW_AXI_M_PORTS(m_axi, AW, MDW, IW)
);
  typedef logic [AW-1:0] addr_t;
  typedef logic [IW-1:0] id_t;
  typedef logic [SDW-1:0] sdata_t;
  typedef logic [SDW/8-1:0] sstrb_t;
  typedef logic [MDW-1:0] mdata_t;
  typedef logic [MDW/8-1:0] mstrb_t;
  typedef logic [0:0] user_t;
  `AXI_TYPEDEF_AW_CHAN_T(aw_chan_t, addr_t, id_t, user_t)
  `AXI_TYPEDEF_W_CHAN_T(s_w_chan_t, sdata_t, sstrb_t, user_t)
  `AXI_TYPEDEF_W_CHAN_T(m_w_chan_t, mdata_t, mstrb_t, user_t)
  `AXI_TYPEDEF_B_CHAN_T(b_chan_t, id_t, user_t)
  `AXI_TYPEDEF_AR_CHAN_T(ar_chan_t, addr_t, id_t, user_t)
  `AXI_TYPEDEF_R_CHAN_T(s_r_chan_t, sdata_t, id_t, user_t)
  `AXI_TYPEDEF_R_CHAN_T(m_r_chan_t, mdata_t, id_t, user_t)
  `AXI_TYPEDEF_REQ_T(s_req_t, aw_chan_t, s_w_chan_t, ar_chan_t)
  `AXI_TYPEDEF_RESP_T(s_resp_t, b_chan_t, s_r_chan_t)
  `AXI_TYPEDEF_REQ_T(m_req_t, aw_chan_t, m_w_chan_t, ar_chan_t)
  `AXI_TYPEDEF_RESP_T(m_resp_t, b_chan_t, m_r_chan_t)
  s_req_t s_req;
  s_resp_t s_rsp;
  m_req_t m_req;
  m_resp_t m_rsp;
  `TBW_AXI_S_CONNECT(s_axi, s_req, s_rsp)
  `TBW_AXI_M_CONNECT(m_axi, m_req, m_rsp)
  axi_dw_converter #(
      .AxiMaxReads(READS),
      .AxiSlvPortDataWidth(SDW),
      .AxiMstPortDataWidth(MDW),
      .AxiAddrWidth(AW),
      .AxiIdWidth(IW),
      .aw_chan_t(aw_chan_t),
      .mst_w_chan_t(m_w_chan_t),
      .slv_w_chan_t(s_w_chan_t),
      .b_chan_t(b_chan_t),
      .ar_chan_t(ar_chan_t),
      .mst_r_chan_t(m_r_chan_t),
      .slv_r_chan_t(s_r_chan_t),
      .axi_mst_req_t(m_req_t),
      .axi_mst_resp_t(m_resp_t),
      .axi_slv_req_t(s_req_t),
      .axi_slv_resp_t(s_resp_t)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .slv_req_i(s_req),
      .slv_resp_o(s_rsp),
      .mst_req_o(m_req),
      .mst_resp_i(m_rsp)
  );
endmodule
