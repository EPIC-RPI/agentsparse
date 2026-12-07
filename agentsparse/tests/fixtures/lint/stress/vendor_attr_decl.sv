// Module:     vendor_attr_decl
// Function:   Stress fixture: a vendor attribute on an array declaration (S9).
// Golden:     model/stress.py::vendor_attr_decl
// Latency:    1 cycle
// Interfaces: see the port list (stress fixture)
// Parameters: none

module vendor_attr_decl #(
    parameter int W = 8,  // payload width
    parameter int DEPTH = 16  // words
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] addr,
    input  logic [W-1:0]             a,
    output logic [W-1:0]             y
);
  (* ram_style = "block" *) logic [W-1:0] mem_q[DEPTH];
  logic [W-1:0] y_q;
  always_ff @(posedge clk) begin
    y_q <= mem_q[0];
  end
  always_ff @(posedge clk) begin
    if (we) mem_q[addr] <= a;
  end
  assign y = y_q;
endmodule
