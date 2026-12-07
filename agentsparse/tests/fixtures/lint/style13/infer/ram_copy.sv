// Inference probe (yosys synth_xilinx): a 64 x 32 memory copied whole through a
// next-state array, registered read (hardware-style v1.3 S9 (e): rejected).
module ram_copy #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 6    // address width
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [AW-1:0] raddr,
    input  logic [ W-1:0] wdata,
    output logic [ W-1:0] rdata
);
  logic [W-1:0] mem_q[1<<AW], mem_d[1<<AW];
  logic [W-1:0] rd_q;
  always_comb begin
    mem_d = mem_q;
    if (we) mem_d[waddr] = wdata;
  end
  always_ff @(posedge clk) begin
    mem_q <= mem_d;
    rd_q  <= mem_q[raddr];
  end
  assign rdata = rd_q;
endmodule
