// Module:     magic_in_ff_index
// Function:   Stress fixture: a literal bit index on a register target.
// Golden:     model/stress.py::magic_in_ff_index
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module magic_in_ff_index #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  logic [W-1:0] x_q;
  always_ff @(posedge clk) begin
    if (!rst_n) x_q <= '0;
    else x_q[5] <= a[5];
  end
  assign y = x_q;
endmodule
