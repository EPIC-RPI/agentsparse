// Module:     flop_rf
// Function:   Lint fixture (v1.3 S9 d): a register file written word by word over a loop of
//             decoded enables and read at an address, 2,048 bits: no memory module (yosys
//             builds 2,048 flip-flops), an S9 finding.
// Golden:     model/demo.py::flop_rf
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module flop_rf (
    input  logic        clk,
    input  logic [63:0] we_dec,
    input  logic [31:0] wdata,
    input  logic [ 5:0] raddr,
    output logic [31:0] rd
);
  logic [31:0] rf_q[64];
  always_ff @(posedge clk)
    for (int i = 0; i < 64; i++) if (we_dec[i]) rf_q[i] <= wdata;  // S9
  assign rd = rf_q[raddr];
endmodule
