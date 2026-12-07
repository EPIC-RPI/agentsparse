// Module:     b12_async_reset
// Function:   Registered copy of a.
// Golden:     model/snip.py::b12_async_reset
// Latency:    1 cycle
// Interfaces: a [level]: a; y [level]: y
// Parameters: W

module b12_async_reset #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);

  logic [W-1:0] y_d, y_q;  // output register

  assign y_d = a;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) y_q <= '0;
    else y_q <= y_d;
  end

  assign y = y_q;

endmodule
