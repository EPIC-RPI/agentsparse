// Module:     b01_latch
// Function:   Passes a when en is high.
// Golden:     model/snip.py::b01_latch
// Latency:    combinational
// Interfaces: a [level]: a; en [level]: en; y [level]: y
// Parameters: W

module b01_latch #(
    parameter int W = 8  // width
) (
    input  logic         en,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);

  always_comb begin
    if (en) y = a;
  end

endmodule
