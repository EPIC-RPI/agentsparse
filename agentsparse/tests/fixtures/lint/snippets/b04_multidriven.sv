// Module:     b04_multidriven
// Function:   Flag set by either condition.
// Golden:     model/snip.py::b04_multidriven
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; y [level]: y
// Parameters: none

module b04_multidriven (
    input  logic a,
    input  logic b,
    output logic y
);

  logic hit;  // either input set

  always_comb begin
    hit = 1'b0;
    if (a) hit = 1'b1;
  end

  always_comb begin
    if (b) hit = 1'b1;
  end

  assign y = hit;

endmodule
