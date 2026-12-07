// Module:     value
// Function:   Lint fixture (v1.3 S3 c): a word selected at a signal index is a named value
//             only from storage, a registered array or a constant table: not from a packed
//             input port nor from an array driven by assigns. A counter step on a
//             constant slice is a counter.
// Golden:     model/demo.py::value
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module value #(
    parameter int unsigned W = 8  // width
) (
    input  logic                clk,
    input  logic                en,
    input  logic [   1:0]       sel,
    input  logic [   3:0][W-1:0] words_i,
    input  logic [ W-1:0]       d,
    output logic [ W-1:0]       y
);
  localparam logic [W-1:0] ROM[4] = '{default: '0};  // a constant table
  logic [W-1:0] lanes[4];
  logic [W-1:0] regs_q[4];
  for (genvar g = 0; g < 4; g++) begin : g_l
    assign lanes[g] = d ^ W'(g);
  end
  logic [W-1:0] i_q, j_q, k_q, r_q, c_q;
  always_ff @(posedge clk) begin
    for (int i = 0; i < 4; i++) regs_q[i] <= d;
    i_q <= words_i[sel];  // S3
    j_q <= lanes[sel];  // S3
    k_q <= regs_q[sel];
    r_q <= ROM[sel];
    if (en) c_q[3:0] <= c_q[3:0] + 1'b1;
  end
  assign y = i_q ^ j_q ^ k_q ^ r_q ^ c_q;
endmodule
