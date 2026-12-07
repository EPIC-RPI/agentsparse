// Module:     s9_attr_pass
// Function:   Lint fixture, hardware-style v1.3 S9 (b): intent attributes, each with a
//             reason comment on its line or the line above.
// Golden:     model/demo.py::s9_attr_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_attr_pass #(
    parameter int unsigned W = 8,  // data width
    parameter int unsigned N = 4   // words
) (
    input  logic                 clk,
    input  logic                 we,
    input  logic [$clog2(N)-1:0] addr,
    input  logic [W-1:0]         a,
    input  logic [W-1:0]         b,
    output logic [W-1:0]         y,
    output logic [2*W-1:0]       p
);
  // why: a 4-word table belongs in LUT RAM, not in a block RAM
  (* ram_style = "distributed" *) logic [W-1:0] mem[N];
  (* use_dsp = "yes" *) logic [2*W-1:0] prod;  // why: closes timing at 300 MHz on a DSP

  assign prod = a * b;

  always_ff @(posedge clk) begin
    if (we) mem[addr] <= a;
  end

  assign y = mem[addr];
  assign p = prod;
endmodule
