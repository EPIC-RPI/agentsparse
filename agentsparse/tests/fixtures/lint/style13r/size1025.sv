// Module:     size1025
// Function:   Lint fixture (v1.3 S9 c): 41 x 25 = 1,025 bits of storage beside a counter,
//             the size set by the parameter defaults: one bit over, an S9 finding.
// Golden:     model/demo.py::size1025
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module size1025 #(
    parameter int unsigned WORDS = 41,  // words
    parameter int unsigned DW    = 25   // data bits
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     we,
    input  logic                     inc,
    input  logic [$clog2(WORDS)-1:0] waddr,
    input  logic [$clog2(WORDS)-1:0] raddr,
    input  logic [           DW-1:0] wdata,
    output logic [           DW-1:0] rd,
    output logic [              7:0] cnt
);
  logic [DW-1:0] mem[WORDS];
  logic [7:0] cnt_q;
  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;  // S9
  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + 1'b1;
  end
  assign cnt = cnt_q;
  assign rd  = mem[raddr];
endmodule
