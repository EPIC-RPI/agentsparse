// Written for the agentsparse tests: a generated top naming a module no file holds; the
// foreign profile reports it as P1 (Verilator cannot elaborate the file as its own top).
module p1_unknown_child (
    input  wire       clk,
    input  wire [7:0] a,
    output wire [7:0] y
);
  missing_vendor_cell #(.W(8)) u_cell (.clk(clk), .d(a), .q(y));
endmodule
