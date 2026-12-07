// Module:     s9_lane_flag
// Function:   Lint fixture: lane writes of a memory word at an address through an
//             indexed part-select (a constant lane, a byte-enable loop, a lane chosen
//             by a signal): each makes its array storage, 2,048 bits in a module that
//             holds three, so S9 (v1.3) reports each; the lane chosen by a signal
//             computes its offset (`lane*B`), an S3 finding.
// Golden:     model/demo.py::s9_lane_flag
// Latency:    0 (combinational read)
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_lane_flag #(
    parameter int unsigned W  = 32,  // word width
    parameter int unsigned AW = 6    // address width (64 words: 2,048 bits)
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // words of each memory
  localparam int unsigned B = 8;  // lane width
  localparam int unsigned NB = W / B;  // lanes a word
  localparam int unsigned LW = $clog2(NB);  // lane-number width
  logic [W-1:0] a_q[WORDS];  // written at a constant lane
  logic [W-1:0] b_q[WORDS];  // written lane by lane in a loop
  logic [W-1:0] c_q[WORDS];  // written at a lane chosen by a signal
  logic [LW-1:0] lane;  // the lane of c_q's write

  assign lane = wdata[W-1-:LW];

  always_ff @(posedge clk) begin
    if (we) a_q[waddr][B+:B] <= wdata[B+:B];  // S9
    if (we) for (int k = 0; k < NB; k++) b_q[waddr][k*B+:B] <= wdata[k*B+:B];  // S9
    if (we) c_q[waddr][lane*B+:B] <= wdata[B-1:0];  // S3 S9
  end

  assign rdata = a_q[raddr] ^ b_q[raddr] ^ c_q[raddr];
endmodule
