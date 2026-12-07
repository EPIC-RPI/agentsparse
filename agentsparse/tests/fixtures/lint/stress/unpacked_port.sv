// Module:     unpacked_port
// Function:   Stress fixture: an unpacked array port and a foreach-free reduction.
// Golden:     model/stress.py::unpacked_port
// Latency:    combinational
// Interfaces: see the port list (stress fixture)
// Parameters: none

module unpacked_port #(
    parameter int W = 8,  // payload width
    parameter int N = 4  // words
) (
    input  logic [W-1:0] a[N],
    output logic [W-1:0] y
);
  always_comb begin
    y = '0;
    for (int i = 0; i < N; i++) y = y ^ a[i];
  end
endmodule
