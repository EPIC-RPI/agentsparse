// Module:     spa_rl
// Function:   One lane of the level product: rl = (hi - lo) L, where L is a stored byte's
//             retained bits (2 x np of them) plus the pad in the dropped bits; spa_deq
//             finishes the page-local key from it one register later. The pad table is
//             spa_deq's (both checked against model/op_spa.py).
// Golden:     model/op_spa.py::level_product
// Latency:    0 (combinational)
// Interfaces: lane [static]: code, np, lo, hi, rl
// Parameters: PAD_PCT
`include "params.svh"

module spa_rl #(
    parameter int unsigned PAD_PCT = `PAD_PCT,  // the pad, percent of the dropped range
    parameter int unsigned BYTE_W  = 8,         // bits of a stored element (int8)
    parameter int unsigned NP_W    = 3          // bits of the planes-read count (1..4)
) (
    input  logic        [  BYTE_W-1:0] code,  // the stored level code
    input  logic        [    NP_W-1:0] np,    // planes read, 1..4
    input  logic signed [  BYTE_W-1:0] lo,    // the page's channel minimum
    input  logic signed [  BYTE_W-1:0] hi,    // the page's channel maximum
    output logic        [2*BYTE_W-1:0] rl
);

  localparam int unsigned PCT = 100;  // PAD_PCT is a percentage
  localparam int unsigned PLANE_W = 2;  // bits of one plane
  localparam int unsigned DROP2 = BYTE_W - PLANE_W;  // dropped bits of a 2-bit read (6)
  localparam int unsigned DROP4 = BYTE_W - 2 * PLANE_W;  // of a 4-bit read (4)
  localparam int unsigned DROP6 = PLANE_W;  // of a 6-bit read (2)
  localparam logic [BYTE_W-1:0] PAD2 = BYTE_W'((PAD_PCT * ((1 << DROP2) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] PAD4 = BYTE_W'((PAD_PCT * ((1 << DROP4) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] PAD6 = BYTE_W'((PAD_PCT * ((1 << DROP6) - 1)) / PCT);
  localparam logic [BYTE_W-1:0] ONES = '1;  // a mask keeping every bit
  localparam int unsigned NP_MAX = BYTE_W / PLANE_W;  // planes of a whole byte (4)

  logic [BYTE_W-1:0] lv, r;

  always_comb begin
    lv = code;
    if (np == NP_W'(1)) lv = (code & (ONES << DROP2)) | PAD2;
    else if (np == NP_W'(2)) lv = (code & (ONES << DROP4)) | PAD4;
    else if (np != NP_W'(NP_MAX)) lv = (code & (ONES << DROP6)) | PAD6;
    r  = BYTE_W'(hi - lo);  // lo <= hi in the unit's domain
    rl = (2 * BYTE_W)'(r) * (2 * BYTE_W)'(lv);
  end

endmodule : spa_rl
