// Module:     flags_big
// Function:   Lint fixture (v1.3 S9 c): a vector of 2,048 valid bits, set at an address and
//             cleared whole: single bits are no array of words, no S9 finding.
// Golden:     model/demo.py::flags_big
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module flags_big (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        set,
    input  logic        clr,
    input  logic [10:0] idx,
    output logic        v
);
  logic [2047:0] valid_q;
  always_ff @(posedge clk) begin
    if (!rst_n) valid_q <= '0;
    else if (clr) valid_q <= '0;
    else if (set) valid_q[idx] <= 1'b1;
  end
  assign v = valid_q[idx];
endmodule
