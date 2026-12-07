// Module:     inst_array_noparam
// Function:   Stress fixture: an array of instances of a vendor primitive, no parameter list.
// Golden:     model/stress.py::inst_array_noparam
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module inst_array_noparam #(
    parameter int W = 8  // payload width
) (
    input  logic [W-1:0] a,
    output logic [W-1:0] y
);
  LUT1 u_lut[W-1:0] (
      .I0(a),
      .O (y)
  );
endmodule
