// Module:     s9_lutram_flag
// Function:   Lint fixture, hardware-style v1.3 S9 (d): the LUT RAM of
//             s9_lutram_pass with a reset on its read register and an always_comb.
// Golden:     model/demo.py::s9_lutram_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_lutram_flag #(
    parameter int unsigned AW = 6,  // address bits: 2**AW words
    parameter int unsigned DW = 32  // data bits per word
) (
    input  logic          clk,
    input  logic          rst_n,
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
    if (we) mem[waddr] <= wdata;  // S9
  end

  always_ff @(posedge clk) begin
    if (!rst_n) rd_b_q <= '0;
    else rd_b_q <= rd_b;
  end

  always_comb rd_b = mem[raddr_b];

  assign rdata_a = mem[raddr_a];
  assign rdata_b = rd_b_q;
endmodule
