// Module:     s9_attr_flag
// Function:   Lint fixture, hardware-style v1.3 S9 (b): an intent attribute without a
//             reason, and steering attributes, which a study's RTL does not carry even
//             with a reason.
// Golden:     model/demo.py::s9_attr_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_attr_flag #(
    parameter int unsigned W = 8,  // data width
    parameter int unsigned N = 4   // words
) (
    input  logic                 clk,
    input  logic                 we,
    input  logic [$clog2(N)-1:0] addr,
    input  logic [W-1:0]         a,
    output logic [W-1:0]         y,
    output logic [W-1:0]         z
);
  (* ram_style = "distributed" *) logic [W-1:0] mem[N];  // S9
  // why: probe the net on the card
  (* mark_debug = "true" *) logic [W-1:0] probe;  // S9
  (* max_fanout = 16 *) logic [W-1:0] fan;  // S9

  assign probe = a;
  assign fan   = a;

  always_ff @(posedge clk) begin
    if (we) mem[addr] <= a;
  end

  assign y = mem[addr] ^ probe;
  assign z = fan;
endmodule
