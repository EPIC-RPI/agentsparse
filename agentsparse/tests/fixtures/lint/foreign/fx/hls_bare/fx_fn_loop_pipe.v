// Written for the agentsparse tests, in the shape an HLS tool gives a
// loop pipeline: its write request `m_axi_gmem_WVALID` is gated by `m_axi_gmem_WREADY`
// combinationally (it only offers a beat the adapter can take). These ports are named
// like the bus but meet the tool's AXI adapter (I_* side), not the bus.
module fx_fn_loop_pipe (
    input  wire       ap_clk,
    input  wire       ap_rst,
    input  wire       ap_start,
    output wire       m_axi_gmem_WVALID,
    input  wire       m_axi_gmem_WREADY,
    output wire [7:0] m_axi_gmem_WDATA
);
  reg [7:0] cnt;
  assign m_axi_gmem_WVALID = ap_start & m_axi_gmem_WREADY;
  assign m_axi_gmem_WDATA  = cnt;
  always @(posedge ap_clk) begin
    if (ap_rst) cnt <= 8'd0;
    else if (m_axi_gmem_WVALID) cnt <= cnt + 8'd1;
  end
endmodule
