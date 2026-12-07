// Module:     mem_const
// Function:   Lint fixture (v1.3 S9 d): the memory template with an output tied to a data
//             constant: no memory module, 2,048 bits beside it, an S9 finding.
// Golden:     model/demo.py::mem_const
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module mem_const (
    input  logic        clk,
    input  logic        we,
    input  logic [ 5:0] waddr,
    input  logic [ 5:0] raddr,
    input  logic [31:0] wdata,
    output logic [31:0] rd,
    output logic [31:0] magic,
    output logic        vld
);
  logic [31:0] mem[64];
  logic [31:0] rd_q;
  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;  // S9
  always_ff @(posedge clk) rd_q <= mem[raddr];
  assign rd    = rd_q;
  assign magic = 32'hdeadbeef;
  assign vld   = 1'b1;
endmodule
