// Written for the agentsparse tests: an AXI write adapter in the tool's naming
// (<function>_<bundle>_m_axi): the HLS side I_WVALID/I_WREADY in, the bus side
// WVALID/WREADY out, one register stage between them (no path from WREADY to WVALID).
module fx_fn_gmem_m_axi (
    input  wire       ACLK,
    input  wire       ARESET,
    output reg        WVALID,
    input  wire       WREADY,
    output reg  [7:0] WDATA,
    input  wire       I_WVALID,
    output wire       I_WREADY,
    input  wire [7:0] I_WDATA
);
  assign I_WREADY = !WVALID;
  always @(posedge ACLK) begin
    if (ARESET) WVALID <= 1'b0;
    else if (I_WVALID && I_WREADY) WVALID <= 1'b1;
    else if (WREADY) WVALID <= 1'b0;
    if (I_WVALID && I_WREADY) WDATA <= I_WDATA;
  end
endmodule
