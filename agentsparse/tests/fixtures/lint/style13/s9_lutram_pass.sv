// Module:     s9_lutram_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (d): a memory module with
//             combinational reads (LUT RAM), 64 x 32 bits, two read ports, the read
//             data of one registered through a named read.
// Golden:     model/demo.py::s9_lutram_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_lutram_pass #(
    parameter int unsigned AW = 6,  // address bits: 2**AW words
    parameter int unsigned DW = 32  // data bits per word
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [DW-1:0] wdata,
    input  logic [AW-1:0] raddr_a,
    input  logic [AW-1:0] raddr_b,
    output logic [DW-1:0] rdata_a,
    output logic [DW-1:0] rdata_b
);
  localparam int unsigned WORDS = 2 ** AW;  // number of words
  logic [DW-1:0] mem[WORDS];
  logic [DW-1:0] rd_b, rd_b_q;

  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    rd_b_q <= rd_b;
  end

  assign rdata_a = mem[raddr_a];
  assign rd_b    = mem[raddr_b];
  assign rdata_b = rd_b_q;
endmodule
