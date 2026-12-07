// Module:     mc_first_set
// Function:   The lowest set bit of req: found, and its index. A binary tree log2(N)
//             levels deep: each node keeps the first set bit of its two children, the
//             left (lower) child winning when it has one.
// Golden:     model/sched.py::first_set
// Latency:    combinational
// Interfaces: req (N bits) -> found, idx (no handshake)
// Parameters: none (module parameter N, a power of two >= 2, set by each instance)
//
// The tree is stored as a heap: node i has children 2i and 2i+1, the leaves N..2N-1 are
// the request bits, node 1 is the answer. A priority loop over N bits synthesises to a
// chain N deep instead of log2(N).

module mc_first_set #(
    parameter int unsigned N = 4  // request bits (a power of two >= 2)
) (
    input  logic [        N-1:0] req,
    output logic                 found,
    output logic [$clog2(N)-1:0] idx
);

  localparam int unsigned L = $clog2(N);  // index bits = tree levels

  logic [2*N-1:1] f;  // node holds a set bit
  logic [2*N-1:1][L-1:0] x;  // index of that bit

  always_comb begin
    for (int i = 0; i < int'(N); i++) begin
      f[N+i] = req[i];
      x[N+i] = L'(i);
    end
    for (int i = int'(N) - 1; i >= 1; i--) begin  // children before parents
      f[i] = f[2*i] || f[2*i+1];
      x[i] = f[2*i] ? x[2*i] : x[2*i+1];
    end
  end

  assign found = f[1];
  assign idx   = x[1];

endmodule : mc_first_set
