// Module:     b03_blocking_ff
// Function:   Two-stage delay line.
// Golden:     model/snip.py::b03_blocking_ff
// Latency:    2 cycles
// Interfaces: a [level]: a; y [level]: y
// Parameters: W

module b03_blocking_ff #(
    parameter int W = 8  // width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);

  logic [W-1:0] s1_q, s2_q;  // the two stages

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s1_q = '0;
      s2_q = '0;
    end else begin
      s1_q = a;
      s2_q = s1_q;
    end
  end

  assign y = s2_q;

endmodule
