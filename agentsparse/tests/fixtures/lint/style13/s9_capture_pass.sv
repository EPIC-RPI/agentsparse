// Module:     s9_capture_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (c): a capture buffer, 8 x 512 bits
//             loaded slot by slot and read whole: each word has a named enable, so it
//             is registers, not storage, and needs no memory module.
// Golden:     model/demo.py::s9_capture_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_capture_pass #(
    parameter int unsigned W = 512,  // slot width
    parameter int unsigned N = 8     // slots (4,096 bits)
) (
    input  logic                 clk,
    input  logic                 we,
    input  logic [$clog2(N)-1:0] slot,
    input  logic [W-1:0]         d,
    output logic [N-1:0][W-1:0]  all
);
  logic [N-1:0][W-1:0] buf_q;
  logic [N-1:0] slot_we;  // one-hot write enables

  assign slot_we = N'(we) << slot;

  always_ff @(posedge clk) begin
    for (int s = 0; s < N; s++) if (slot_we[s]) buf_q[s] <= d;
  end

  assign all = buf_q;
endmodule
