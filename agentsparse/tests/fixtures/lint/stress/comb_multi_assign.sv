// Module:     comb_multi_assign
// Function:   Stress fixture: two targets assigned by one comma-separated continuous assign.
// Golden:     model/stress.py::comb_multi_assign
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module comb_multi_assign #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] t;
  assign t = ~a, y = t;
endmodule
