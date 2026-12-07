// Module:     s13_int_pass
// Function:   Lint fixture: loop indices (`for (int i ...)`, a genvar) compared with
//             unsigned bounds, the way loops are written: no S13 finding.
// Golden:     model/demo.py::s13_int_pass
// Latency:    0 (combinational)
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s13_int_pass #(
    parameter int unsigned L  = 8,  // lanes
    parameter int unsigned NW = 4   // width of the active-lane count
) (
    input  logic [NW-1:0] n_act,
    input  logic [ L-1:0] a,
    output logic [ L-1:0] y,
    output logic [ L-1:0] g
);
  always_comb begin
    for (int i = 0; i < L; i++) y[i] = a[i] && (i < n_act);
  end
  for (genvar k = 0; k < L; k++) begin : g_lane
    assign g[k] = a[k] && (k < n_act);
  end
endmodule
