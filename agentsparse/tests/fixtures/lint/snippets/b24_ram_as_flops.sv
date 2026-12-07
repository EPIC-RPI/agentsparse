// Module:     b24_ram_as_flops
// Function:   1024 x 32 single-port RAM, synchronous read.
// Golden:     model/snip.py::b24_ram_as_flops
// Latency:    1 cycle
// Interfaces: w [level]: we, waddr, wdata; r [level]: raddr, rdata
// Parameters: W, N, AW

module b24_ram_as_flops #(
    parameter int W = 32,  // width
    parameter int N = 1024,  // words
    parameter int AW = 10  // address width
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);

  logic [W-1:0] mem_d[N], mem_q[N];  // storage
  logic [W-1:0] rd_d, rd_q;  // read register

  always_comb begin
    mem_d = mem_q;
    if (we) mem_d[waddr] = wdata;
    rd_d = mem_q[raddr];
  end

  always_ff @(posedge clk) begin
    mem_q <= mem_d;
    rd_q  <= rd_d;
  end

  assign rdata = rd_q;

endmodule
