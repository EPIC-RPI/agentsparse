// Module:     gen_case
// Function:   Stress fixture: a generate case with named blocks.
// Golden:     model/stress.py::gen_case
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module gen_case #(
    parameter int W = 8,  // payload width
    parameter int MODE = 0  // 0 pass, else invert
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  case (MODE)
    0: begin : g_pass
      assign y = a;
    end
    default: begin : g_inv
      assign y = ~a;
    end
  endcase
endmodule
