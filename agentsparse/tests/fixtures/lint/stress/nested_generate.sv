// Module:     nested_generate
// Function:   Stress fixture: a generate loop nested in a generate if.
// Golden:     model/stress.py::nested_generate
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module nested_generate #(
    parameter int W = 8,  // payload width
    parameter bit EN = 1'b1  // reverse the bits
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  if (EN) begin : g_on
    for (genvar g = 0; g < W; g++) begin : g_bit
      assign y[g] = a[W-1-g];
    end
  end else begin : g_off
    assign y = a;
  end
endmodule
