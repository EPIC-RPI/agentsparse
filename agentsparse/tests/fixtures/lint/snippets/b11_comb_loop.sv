// Module:     b11_comb_loop
// Function:   Grant logic.
// Golden:     model/snip.py::b11_comb_loop
// Latency:    combinational
// Interfaces: x [level]: x; z [level]: z; y [level]: y
// Parameters: none

module b11_comb_loop (
    input  logic x,
    input  logic z,
    output logic y
);

  logic p, q;  // grant terms

  assign p = x & q;
  assign q = p | z;
  assign y = q;

endmodule
