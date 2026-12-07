// Module:     b05_multidriven_inst
// Function:   Two inverters onto one net.
// Golden:     model/snip.py::b05_multidriven_inst
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; y [level]: y
// Parameters: none

module b05_multidriven_inst (
    input  logic a,
    input  logic b,
    output logic y
);

  logic n;  // shared net

  b05_child u_a (
      .x(a),
      .z(n)
  );
  b05_child u_b (
      .x(b),
      .z(n)
  );

  assign y = n;

endmodule
