// Module:     function_body
// Function:   Stress fixture: a function whose body holds a magic number.
// Golden:     model/stress.py::function_body
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module function_body #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  function automatic logic [W-1:0] bump(input logic [W-1:0] v);
    return v + W'(3);
  endfunction
  assign y = bump(a);
endmodule
