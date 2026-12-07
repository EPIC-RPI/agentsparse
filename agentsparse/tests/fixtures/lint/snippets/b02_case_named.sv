// Module:     b02_case_named
// Function:   Selects one of three operations.
// Golden:     model/snip.py::b02_case_named
// Latency:    combinational
// Interfaces: a [level]: a; b [level]: b; op [level]: op; y [level]: y
// Parameters: W

module b02_case_named #(
    parameter int W = 8  // width
) (
    input  logic [  1:0] op,
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    output logic [W-1:0] y
);

  localparam logic [1:0] OpAdd = 2'd0;  // a + b
  localparam logic [1:0] OpSub = 2'd1;  // a - b
  localparam logic [1:0] OpAnd = 2'd2;  // a & b

  always_comb begin
    case (op)
      OpAdd: y = a + b;
      OpSub: y = a - b;
      OpAnd: y = a & b;
    endcase
  end

endmodule
