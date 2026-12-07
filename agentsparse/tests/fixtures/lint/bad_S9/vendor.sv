// Module:     vendor
// Function:   Lint fixture: a vendor primitive, a vendor attribute, an inferred memory.
// Golden:     model/demo.py::vendor
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module vendor (
    input  logic clk,
    input  logic we,
    input  logic d,
    input  logic [1:0] addr,
    output logic q
);
  localparam int unsigned DEPTH = 4;  // entries in the inferred memory

  (* ram_style = "distributed" *) logic mem_q[DEPTH];

  always_ff @(posedge clk) begin
    if (we) mem_q[addr] <= d;
  end

  FDRE u_ff (
      .C (clk),
      .CE(we),
      .R (we),
      .D (d),
      .Q (q)
  );
endmodule
