// Module:     packed_small
// Function:   Lint fixture (v1.3 S9 c): a packed 32 x 32 array written at an address beside a
//             counter: inside the allowance, no finding; a note says it becomes flip-flops.
// Golden:     model/demo.py::packed_small
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module packed_small #(
    parameter int unsigned WORDS = 32,  // words
    parameter int unsigned DW    = 32   // data bits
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
  logic [WORDS-1:0][DW-1:0] mem;
  logic [7:0] cnt_q;
  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;
  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + 1'b1;
  end
  assign cnt = cnt_q;
  assign rd  = mem[raddr];
endmodule
