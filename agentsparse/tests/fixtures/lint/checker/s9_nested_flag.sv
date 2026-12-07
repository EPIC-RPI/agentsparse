// Module:     s9_nested_flag
// Function:   Lint fixture: memory writes under a nested enable, in a case, to a
//             lane slice of the word: each array is storage of 2,048 bits in a module
//             that holds three, so S9 (v1.3) reports each wherever its write stands;
//             S3 rejects only the case (a nested enable and a constant slice of a word
//             are v1.3 forms).
// Golden:     model/demo.py::s9_nested_flag
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module s9_nested_flag #(
    parameter int unsigned W  = 16,  // word width
    parameter int unsigned AW = 7    // address width (128 words: 2,048 bits)
) (
    input  logic          clk,
    input  logic          we,
    input  logic          sel,
    input  logic          hi,
    input  logic [AW-1:0] waddr,
    input  logic [ W-1:0] wdata,
    input  logic [AW-1:0] raddr,
    output logic [ W-1:0] rdata
);
  localparam int unsigned WORDS = 1 << AW;  // words of each memory
  localparam int unsigned HW = W / 2;  // half a word
  logic [W-1:0] a_q[WORDS];  // memory written under a nested enable
  logic [W-1:0] b_q[WORDS];  // memory written in a case
  logic [W-1:0] c_q[WORDS];  // memory written by halves

  always_ff @(posedge clk) begin
    if (we) begin
      if (sel) a_q[waddr] <= wdata;  // S9
    end
    case (sel)  // S3
      1'b1: b_q[waddr] <= wdata;  // S9
      default: ;
    endcase
    if (hi) c_q[waddr][HW-1:0] <= wdata[HW-1:0];  // S9
  end

  assign rdata = a_q[raddr] ^ b_q[raddr] ^ c_q[raddr];
endmodule
