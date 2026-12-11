// Module:     l4_mpick
// Function:   The mantissas of a code beat's two groups: in a block row the 32-bit slice
//             msel of the row's mantissa word, in a head row m_row for both.
// Golden:     model/l4.py::mpick
// Latency:    0 (combinational)
// Interfaces: beat [level]: mword, msel, head, mrow (msel: the code beat's index mod 8);
//             mantissas [level]: m0, m1 (group 2 b and 2 b + 1 of code beat b)
// Parameters: BEAT_W, M_W

`include "params.svh"

module l4_mpick #(
    parameter int unsigned BEAT_W = `BEAT_W,  // mantissa word bits
    parameter int unsigned M_W    = `M_W,     // mantissa bits
    localparam int unsigned MSEL_W = $clog2(BEAT_W / (2 * M_W))  // code beats a word: 8
) (
    input  logic [BEAT_W-1:0] mword,
    input  logic [MSEL_W-1:0] msel,
    input  logic              head,
    input  logic [   M_W-1:0] mrow,
    output logic [   M_W-1:0] m0,
    output logic [   M_W-1:0] m1
);

  logic [2*M_W-1:0] pair;  // the two mantissas of the beat's groups in a block row
  assign pair = mword[msel*2*M_W+:2*M_W];
  assign m0   = head ? mrow : pair[M_W-1:0];
  assign m1   = head ? mrow : pair[2*M_W-1:M_W];

endmodule : l4_mpick
