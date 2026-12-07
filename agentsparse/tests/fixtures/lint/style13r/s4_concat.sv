// Module:     s4_concat
// Function:   Lint fixture (v1.3 S4): stems paired position by position through a
//             concatenation: `{p_q, r_q} <= {a_d, c_d}` pairs `p_q` with `a_d`.
// Golden:     model/demo.py::s4_concat
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s4_concat (
    input  logic       clk,
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic [7:0] y
);
  logic [7:0] a_d, c_d, p_q, r_q, a_q, c_q;
  assign a_d = a;
  assign c_d = b;
  always_ff @(posedge clk) begin
    {p_q, r_q} <= {a_d, c_d};  // S4
    {a_q, c_q} <= {a_d, c_d};
  end
  assign y = p_q ^ r_q ^ a_q ^ c_q;
endmodule
