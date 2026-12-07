// Written for the agentsparse tests: the same loop pipeline wired straight to the module's
// own bus ports, with no adapter: its m_axi_gmem_* ports are the bus, S6 reports it.
module fx_bare (
    input  wire       ap_clk,
    input  wire       ap_rst,
    output wire       m_axi_gmem_WVALID,
    input  wire       m_axi_gmem_WREADY,
    output wire [7:0] m_axi_gmem_WDATA
);
  fx_fn_loop_pipe u_loop (.ap_clk(ap_clk), .ap_rst(ap_rst), .ap_start(1'b1),
                          .m_axi_gmem_WVALID(m_axi_gmem_WVALID),
                          .m_axi_gmem_WREADY(m_axi_gmem_WREADY),
                          .m_axi_gmem_WDATA(m_axi_gmem_WDATA));
endmodule
