// Module:     gen_flag
// Function:   Lint fixture (v1.3 S9 c): an array declared in a generate loop counts once per
//             iteration: 4 x 32 x 32 = 4,096 bits beside a counter, an S9 finding.
// Golden:     model/demo.py::gen_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module gen_flag #(
    parameter int unsigned N = 4,  // banks
    parameter int unsigned WORDS = 32  // words of each bank
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic [            N-1:0] we,
    input  logic                     inc,
    input  logic [$clog2(WORDS)-1:0] waddr,
    input  logic [$clog2(WORDS)-1:0] raddr,
    input  logic [             31:0] wdata,
    output logic [      N-1:0][31:0] rd,
    output logic [              7:0] cnt
);
  logic [7:0] cnt_q;
  for (genvar g = 0; g < N; g++) begin : g_b
    logic [31:0] mem[WORDS];
    always_ff @(posedge clk) if (we[g]) mem[waddr] <= wdata;  // S9
    assign rd[g] = mem[raddr];
  end
  always_ff @(posedge clk) begin
    if (!rst_n) cnt_q <= '0;
    else if (inc) cnt_q <= cnt_q + 1'b1;
  end
  assign cnt = cnt_q;
endmodule
