// Module:     struct_packed
// Function:   Stress fixture: a packed struct typedef, its fields written in always_comb.
// Golden:     model/stress.py::struct_packed
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module struct_packed #(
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
    r_d   = r_q;
    r_d.a = a;
    r_d.b = |a;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) r_q <= '0;
    else r_q <= r_d;
  end

  assign y = r_q.b ? r_q.a : '0;
endmodule
