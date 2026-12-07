// Module:     case_inside_range
// Function:   Stress fixture: case inside with value ranges.
// Golden:     model/stress.py::case_inside_range
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module case_inside_range #(
    parameter int W = 8,  // payload width
    parameter int LO = 0,  // lowest value cleared
    parameter int HI = 1   // highest value cleared
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  always_comb begin
    unique case (a) inside
      [LO : HI]: y = '0;
      default:   y = a;
    endcase
  end
endmodule
