// Module:     s9_lane_pass
// Function:   Lint fixture: indexed part-select writes that make no storage over
//             1,024 bits: a lane of a word at a constant address, and a packed vector
//             written at a lane chosen by a signal (32 bits; its offset `lane*B` is
//             computed, an S3 finding in v1.3).
// Golden:     model/demo.py::s9_lane_pass
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_lane_pass #(
    parameter int unsigned W = 32,  // word width
    parameter int unsigned N = 4    // words
) (
    input  logic         clk,
    input  logic         we,
    input  logic [W-1:0] wdata,
    output logic [W-1:0] rdata
);
  localparam int unsigned B = 8;  // lane width
  localparam int unsigned NB = W / B;  // lanes a word
  localparam int unsigned LW = $clog2(NB);  // lane-number width
  localparam int unsigned LAST = N - 1;  // the last word
  logic [W-1:0] a_q[N];  // words written by lanes at a constant address
  logic [W-1:0] v_q;  // one word written at a lane chosen by a signal
  logic [LW-1:0] lane;  // the lane of v_q's write

  assign lane = wdata[W-1-:LW];

  always_ff @(posedge clk) begin
    if (we) a_q[LAST][B+:B] <= wdata[B+:B];
    if (we) v_q[lane*B+:B] <= wdata[B-1:0];  // S3
  end

  assign rdata = a_q[LAST] ^ v_q;
endmodule
