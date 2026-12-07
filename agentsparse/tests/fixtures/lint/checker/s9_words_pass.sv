// Module:     s9_words_pass
// Function:   Lint fixture: word-by-word copies that are no flip-flop memory: 32
//             lanes of a generate loop (no word addressed by a signal); and a 16-word
//             struct table written by index and read at an address (128 bits, at most
//             1,024: v1.3 S9 lets the using module keep it).
// Golden:     model/demo.py::s9_words_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_words_pass #(
    parameter int unsigned W     = 8,   // lane and word width
    parameter int unsigned LANES = 32,  // pipeline lanes
    parameter int unsigned AW    = 4    // table address width (16 words)
) (
    input  logic               clk,
    input  logic [LANES*W-1:0] a,
    output logic [LANES*W-1:0] y,
    input  logic               we,
    input  logic [     AW-1:0] waddr,
    input  logic [      W-1:0] wdata,
    input  logic [     AW-1:0] raddr,
    output logic [      W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // table words
  localparam int unsigned HW = W / 2;  // half a word
  typedef struct packed {
    logic [HW-1:0] hi;  // upper half
    logic [HW-1:0] lo;  // lower half
  } ent_t;
  logic [W-1:0] lane_q[LANES];  // lane values
  logic [W-1:0] lane_d[LANES];  // next lane values
  ent_t tab[WORDS];  // small table

  for (genvar g = 0; g < LANES; g++) begin : g_lane
    assign lane_d[g] = a[W*g+:W];
    always_ff @(posedge clk) begin
      lane_q[g] <= lane_d[g];
    end
    assign y[W*g+:W] = lane_q[g];
  end

  always_ff @(posedge clk) begin
    if (we) tab[waddr] <= wdata;
  end

  assign rdata = tab[raddr];
endmodule
