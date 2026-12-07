// Module:     struct_field_ff
// Function:   Stress fixture: struct fields registered one by one.
// Golden:     model/stress.py::struct_field_ff
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module struct_field_ff #(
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
    r_d.a = a;
    r_d.b = |a;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      r_q.a <= '0;
      r_q.b <= 1'b0;
    end else begin
      r_q.a <= r_d.a;
      r_q.b <= r_d.b;
    end
  end

  assign y = r_q.b ? r_q.a : '0;
endmodule
