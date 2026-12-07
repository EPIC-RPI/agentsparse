// Module:     s9_loop_flag
// Function:   Lint fixture: a 256 x 32 memory built from flip-flops, registered word
//             by word in a for loop: the same flops as `mem_q <= mem_d`, an S9 finding.
// Golden:     model/demo.py::s9_loop_flag
// Latency:    0 (combinational read)
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_loop_flag #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 8    // address width (256 words)
) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // words of the memory
  logic [W-1:0] mem_q[WORDS];  // contents
  logic [W-1:0] mem_d[WORDS];  // next contents

  always_comb begin
    for (int i = 0; i < WORDS; i++) mem_d[i] = mem_q[i];
    if (we) mem_d[waddr] = wdata;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) for (int i = 0; i < WORDS; i++) mem_q[i] <= '0;
    else for (int i = 0; i < WORDS; i++) mem_q[i] <= mem_d[i];  // S9
  end

  assign rdata = mem_q[raddr];
endmodule
