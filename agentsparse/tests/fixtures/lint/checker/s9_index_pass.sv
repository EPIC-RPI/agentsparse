// Module:     s9_index_pass
// Function:   Lint fixture: array writes at indices of parameters and loop variables
//             only (constant selects, lanes, a shift by one word): no inferred memory.
// Golden:     model/demo.py::s9_index_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_index_pass #(
    parameter int unsigned W = 8,  // word width
    parameter int unsigned N = 4   // words
) (
    input  logic         clk,
    input  logic         en,
    input  logic [W-1:0] d,
    output logic [W-1:0] y
);
  localparam int unsigned LAST = N - 1;  // the last word
  logic [W-1:0] sh_q [N];  // a shift register of words
  logic [W-1:0] tab_q[N];  // words loaded at fixed places

  always_ff @(posedge clk) begin
    if (en) sh_q[0] <= d;
    if (en) for (int i = 1; i < N; i++) sh_q[i] <= sh_q[i-1];
    if (en) tab_q[LAST] <= d;
    if (en) for (int i = 0; i < LAST; i++) tab_q[i] <= sh_q[i+1];
  end

  assign y = sh_q[LAST] ^ tab_q[0];
endmodule
