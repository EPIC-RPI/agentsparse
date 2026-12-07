// Written for the agentsparse tests: an AXI read-address issuer with upper-case port
// names, as generators write them, whose ARVALID follows ARREADY combinationally (S6
// under the foreign profile).
module gen_axi_read (
    input  wire        ap_clk,
    input  wire        ap_rst_n,
    input  wire        go,
    input  wire [63:0] base,
    output wire        m_axi_gmem_ARVALID,
    input  wire        m_axi_gmem_ARREADY,
    output wire [63:0] m_axi_gmem_ARADDR,
    input  wire        m_axi_gmem_RVALID,
    output wire        m_axi_gmem_RREADY,
    input  wire [255:0] m_axi_gmem_RDATA
);
  reg pending;
  always @(posedge ap_clk) begin
    if (!ap_rst_n) pending <= 1'b0;
    else if (go) pending <= 1'b1;
    else if (m_axi_gmem_ARREADY) pending <= 1'b0;
  end
  assign m_axi_gmem_ARVALID = pending & m_axi_gmem_ARREADY;
  assign m_axi_gmem_ARADDR  = base;
  assign m_axi_gmem_RREADY  = 1'b1;
endmodule
