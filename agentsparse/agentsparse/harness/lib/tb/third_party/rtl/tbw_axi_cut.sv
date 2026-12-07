// Test fixture: the vendored PULP `axi_cut` (a register slice on all five AXI4 channels)
// between flat AXI4 ports.
`include "axi/typedef.svh"
`include "tbw_axi_flat.svh"
module tbw_axi_cut #(
    parameter int unsigned AW = 32,
    parameter int unsigned DW = 64,
    parameter int unsigned IW = 4
) (
    input logic clk,
    input logic rst_n,
    `TBW_AXI_S_PORTS(s_axi, AW, DW, IW),
    `TBW_AXI_M_PORTS(m_axi, AW, DW, IW)
);
  typedef logic [AW-1:0] addr_t;
  typedef logic [IW-1:0] id_t;
  typedef logic [DW-1:0] data_t;
  typedef logic [DW/8-1:0] strb_t;
  typedef logic [0:0] user_t;
  `AXI_TYPEDEF_ALL(axi, addr_t, id_t, data_t, strb_t, user_t)
  axi_req_t s_req, m_req;
  axi_resp_t s_rsp, m_rsp;
  `TBW_AXI_S_CONNECT(s_axi, s_req, s_rsp)
  `TBW_AXI_M_CONNECT(m_axi, m_req, m_rsp)
  axi_cut #(
      .aw_chan_t(axi_aw_chan_t),
      .w_chan_t(axi_w_chan_t),
      .b_chan_t(axi_b_chan_t),
      .ar_chan_t(axi_ar_chan_t),
      .r_chan_t(axi_r_chan_t),
      .axi_req_t(axi_req_t),
      .axi_resp_t(axi_resp_t)
  ) u_cell (
      .clk_i(clk),
      .rst_ni(rst_n),
      .slv_req_i(s_req),
      .slv_resp_o(s_rsp),
      .mst_req_o(m_req),
      .mst_resp_i(m_rsp)
  );
endmodule
