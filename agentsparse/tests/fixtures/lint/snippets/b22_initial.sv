// Module:     b22_initial
// Function:   Free-running counter.
// Golden:     model/snip.py::b22_initial
// Latency:    1 cycle
// Interfaces: y [level]: y
// Parameters: W

module b22_initial #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    output logic [W-1:0] y
);

  logic [W-1:0] cnt_d, cnt_q;  // count

  initial cnt_q = '0;

  assign cnt_d = cnt_q + 1'b1;

  always_ff @(posedge clk) begin
    cnt_q <= cnt_d;
  end

  assign y = cnt_q;

endmodule
