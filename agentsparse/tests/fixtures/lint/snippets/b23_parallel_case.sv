// Module:     b23_parallel_case
// Function:   Priority encoder of a 3-bit request.
// Golden:     model/snip.py::b23_parallel_case
// Latency:    combinational
// Interfaces: req [level]: req; g [level]: g
// Parameters: none

module b23_parallel_case (
    input  logic [2:0] req,
    output logic [1:0] g
);

  always_comb begin
    g = 2'd0;
    casez (req)  // synopsys parallel_case
      3'b1??:  g = 2'd2;
      3'b?1?:  g = 2'd1;
      3'b??1:  g = 2'd0;
      default: g = 2'd0;
    endcase
  end

endmodule
