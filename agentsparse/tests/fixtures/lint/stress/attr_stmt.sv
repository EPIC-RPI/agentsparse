// Module:     attr_stmt
// Function:   Stress fixture: an attribute on a case statement inside always_comb.
// Golden:     model/stress.py::attr_stmt
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module attr_stmt #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    input  logic [1:0]   sel,
    output logic [W-1:0] y
);
  always_comb begin
    y = '0;
    (* parallel_case *)
    case (sel)
      2'd0:    y = a;
      2'd1:    y = ~a;
      default: y = '0;
    endcase
  end
endmodule
