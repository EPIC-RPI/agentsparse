// Module:     two_mem_only
// Function:   Lint fixture (v1.3 S9 c, d): two 1,024-bit arrays and nothing else: no logic
//             beside them, but no memory module either (that holds one array).
// Golden:     model/demo.py::two_mem_only
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module two_mem_only (
    input  logic        clk,
    input  logic        we,
    input  logic [ 4:0] waddr,
    input  logic [ 4:0] raddr,
    input  logic [31:0] wdata,
    output logic [31:0] rd,
    output logic [31:0] rd2
);
  logic [31:0] mem[32];
  logic [31:0] mem2[32];
  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;  // S9
  always_ff @(posedge clk) if (we) mem2[waddr] <= wdata;
  assign rd  = mem[raddr];
  assign rd2 = mem2[raddr];
endmodule
