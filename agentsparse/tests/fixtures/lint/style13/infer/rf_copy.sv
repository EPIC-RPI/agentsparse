// Inference probe (yosys synth_xilinx): the register file of rf_idx.sv copied whole
// through a next-state array (hardware-style v1.3 S9 (e): rejected at any size).
module rf_copy #(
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
  logic [W-1:0] rf_q[1<<AW], rf_d[1<<AW];
  always_comb begin
    rf_d = rf_q;
    if (we) rf_d[waddr] = wdata;
  end
  always_ff @(posedge clk) rf_q <= rf_d;
  assign rdata = rf_q[raddr];
endmodule
