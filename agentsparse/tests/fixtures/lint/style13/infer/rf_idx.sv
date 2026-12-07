// Inference probe (yosys synth_xilinx): an 8 x 32 register file written by index in the
// clocked block, read combinationally (hardware-style v1.3 S9: accepted in any module).
module rf_idx #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 3    // address width
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata
);
  logic [W-1:0] rf[1<<AW];
  always_ff @(posedge clk) begin
    if (we) rf[waddr] <= wdata;
  end
  assign rdata = rf[raddr];
endmodule
