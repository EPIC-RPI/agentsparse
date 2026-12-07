// Written for the agentsparse tests: the HLS function's top: the bus ports
// m_axi_gmem_* come from the adapter; the loop pipeline's same-named ports go to the
// adapter's I_* side through the function's state (a mux, as the tool writes it).
module fx_fn (
    input  wire       ap_clk,
    input  wire       ap_rst_n,
    input  wire       ap_start,
    output wire       m_axi_gmem_WVALID,
    input  wire       m_axi_gmem_WREADY,
    output wire [7:0] m_axi_gmem_WDATA
);
  wire       pipe_wvalid, pipe_wready, i_wready;
  wire [7:0] pipe_wdata;
  reg        running;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) running <= 1'b0;
    else if (ap_start) running <= 1'b1;
  end
  assign pipe_wready = running ? i_wready : 1'b0;
  fx_fn_loop_pipe grp_loop (.ap_clk(ap_clk), .ap_rst(!ap_rst_n), .ap_start(running),
                            .m_axi_gmem_WVALID(pipe_wvalid), .m_axi_gmem_WREADY(pipe_wready),
                            .m_axi_gmem_WDATA(pipe_wdata));
  fx_fn_gmem_m_axi gmem_m_axi_U (.ACLK(ap_clk), .ARESET(!ap_rst_n),
                                 .WVALID(m_axi_gmem_WVALID), .WREADY(m_axi_gmem_WREADY),
                                 .WDATA(m_axi_gmem_WDATA), .I_WVALID(running & pipe_wvalid),
                                 .I_WREADY(i_wready), .I_WDATA(pipe_wdata));
endmodule
