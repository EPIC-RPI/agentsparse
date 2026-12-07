// Module:     assign_pattern
// Function:   Stress fixture: an assignment pattern as the reset value of a struct.
// Golden:     model/stress.py::assign_pattern
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module assign_pattern #(
    parameter int W = 8  // payload width
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  typedef struct packed {
    logic [W-1:0] a;
    logic         b;
  } pkt_t;
  pkt_t r_q, r_d;

  always_comb begin
    r_d = '{a: a, b: |a};
  end

  always_ff @(posedge clk) begin
    if (!rst_n) r_q <= '{default: '0};
    else r_q <= r_d;
  end

  assign y = r_q.b ? r_q.a : '0;
endmodule
