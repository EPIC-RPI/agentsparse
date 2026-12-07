// Module:     two_arrays
// Function:   Lint fixture (v1.3 S9 c): two 1,024-bit arrays beside a counter: 2,048 bits
//             in all, over the module's allowance (it is per module).
// Golden:     model/demo.py::two_arrays
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module two_arrays (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we,
    input  logic        inc,
    input  logic [ 4:0] waddr,
    input  logic [ 4:0] raddr,
    input  logic [31:0] wdata,
    output logic [31:0] rd,
    output logic [ 7:0] cnt
);
  logic [31:0] mem[32];
  logic [31:0] mem2[32];
  logic [7:0] cnt_q;
  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;  // S9
  always_ff @(posedge clk) if (we) mem2[waddr] <= wdata;
  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + 1'b1;
  end
  assign cnt = cnt_q;
  assign rd  = mem[raddr] ^ mem2[raddr];
endmodule
