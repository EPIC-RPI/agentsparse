// Module:     s9_index_flag
// Function:   Lint fixture: a write at an index that mixes a signal with a parameter
//             (a slice of the address) is a write at an address, so the array is
//             storage: 2,048 bits in a module that also computes, an S9 finding
//             (v1.3). The offset `^ OFF` computes the address, an S3 finding.
// Golden:     model/demo.py::s9_index_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_index_flag #(
    parameter int unsigned W  = 8,  // word width
    parameter int unsigned AW = 8   // address width (256 words: a flop-memory size too)
) (
    input  logic          clk,
    input  logic          we,
    input  logic          wo,
    input  logic [  AW:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // words of the memory
  localparam logic [AW-1:0] OFF = AW'(WORDS / 2);  // the second half of the memory
  logic [W-1:0] mem_q[WORDS];  // contents
  logic [W-1:0] rd_q;  // registered read

  always_ff @(posedge clk) begin
    if (we) mem_q[waddr[AW-1:0]] <= wdata;  // S9
    else if (wo) mem_q[waddr[AW-1:0]^OFF] <= wdata;  // S3
    rd_q <= mem_q[raddr];
  end

  assign rdata = rd_q ^ W'(waddr[AW]);
endmodule
