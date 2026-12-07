// Module:     inst_array
// Function:   Stress fixture: an array of instances of a vendor primitive.
// Golden:     model/stress.py::inst_array
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module inst_array #(
    parameter int W = 8,  // payload width
    parameter bit [1:0] INIT = 2'b01  // LUT truth table
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  LUT1 #(.INIT(INIT)) u_lut[W-1:0] (
      .I0(a),
      .O (y)
  );
endmodule
