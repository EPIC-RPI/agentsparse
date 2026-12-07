// Module:     s9_capture_flag
// Function:   Lint fixture, hardware-style v1.3 S9 (c): the buffer of s9_capture_pass
//             written at an address: 4,096 bits of storage that no memory module can
//             serve (it is read whole).
// Golden:     model/demo.py::s9_capture_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_capture_flag #(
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
  always_ff @(posedge clk) begin
    if (we) buf_q[slot] <= d;  // S9
  end

  assign all = buf_q;
endmodule
